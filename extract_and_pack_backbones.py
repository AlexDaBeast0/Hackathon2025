from pathlib import Path
from Bio.PDB import MMCIFParser
import numpy as np
import torch
import sys

ROOT = Path('/projects/parisahlab/alfa/projects/Hackathon2025'); assert ROOT.exists()
DATA = ROOT / 'database' / 'rna3db-mmcifs'; assert DATA.exists()
DATA_TRAINING = DATA / 'train_set'; assert DATA_TRAINING.exists()
DATA_TRAINING_BINARY = DATA / 'train_set_binary'; assert DATA_TRAINING_BINARY.exists()

parser = MMCIFParser(QUIET=True)

# Canonical backbone atom order
BACKBONE_ORDER = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'"]
N_ATOMS = len(BACKBONE_ORDER)

# Allowed canonical residue names
CANONICAL_RES = {"A", "U", "G", "C"}

# Check if residue is canonical RNA
def is_canonical_residue(residue):
    resname = residue.get_resname().upper()

    if resname not in CANONICAL_RES:
        return False

    # Reject triphosphate / modified phosphates
    for bad in ["PA", "PB", "PG"]:
        if bad in residue.child_dict:
            return False

    # Must contain a normal phosphate "P"
    if "P" not in residue.child_dict:
        return False

    return True

# Extract canonical backbone atom coordinates for a chain
# Returns None if ANY residue is non-canonical
def extract_chain_data(chain):
    residues = list(chain.get_residues())
    L = len(residues)

    coords = np.zeros((L, N_ATOMS, 3), dtype=np.float32)
    mask = np.zeros((L, N_ATOMS), dtype=bool)
    res_ids = np.zeros((L,), dtype=np.int32)

    for i, residue in enumerate(residues):
        # Check canonical
        if not is_canonical_residue(residue):
            return None  # reject whole chain

        res_ids[i] = residue.get_id()[1]

        # Retrieve backbone atoms
        for j, atom_name in enumerate(BACKBONE_ORDER):
            atom = residue.child_dict.get(atom_name, None)

            if atom is None:
                return None  # missing backbone atom → reject chain

            coords[i, j] = atom.get_coord().astype(np.float32)
            mask[i, j] = True

    return coords, mask, res_ids

def torsion_angle(a, b, c, d):
    """
    Returns torsion angle in radians between four points a-b-c-d.
    """
    b1 = b - a
    b2 = c - b
    b3 = d - c

    # normals
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)

    # normalize normals
    n1 /= np.linalg.norm(n1) + 1e-8
    n2 /= np.linalg.norm(n2) + 1e-8

    # unit vector along b2
    m1 = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-8))

    x = np.dot(n1, n2)
    y = np.dot(m1, n2)

    return np.arctan2(y, x)

# Torsion angles (alpha through zeta)
def compute_torsions(coords, mask):
    """
    coords: (L, 8, 3) in BACKBONE_ORDER
    mask:   (L, 8)
    Returns:
        torsions: (L, 6) for α, β, γ, δ, ε, ζ
    """
    L = coords.shape[0]
    torsions = np.full((L, 6), np.nan, dtype=np.float32)

    # Atom index shortcuts
    P, OP1, OP2, O5, C5, C4, C3, O3 = 0,1,2,3,4,5,6,7

    for i in range(L):
        # --- α: O3'_(i-1) - P_i - O5'_i - C5'_i
        if i > 0:
            if all([mask[i-1, O3], mask[i, P], mask[i, O5], mask[i, C5]]):
                torsions[i, 0] = torsion_angle(coords[i-1, O3], coords[i, P], coords[i, O5], coords[i, C5])

        # --- β: P_i - O5'_i - C5'_i - C4'_i
        if all([mask[i, P], mask[i, O5], mask[i, C5], mask[i, C4]]):
            torsions[i, 1] = torsion_angle(coords[i, P], coords[i, O5], coords[i, C5], coords[i, C4])

        # --- γ: O5'_i - C5'_i - C4'_i - C3'_i
        if all([mask[i, O5], mask[i, C5], mask[i, C4], mask[i, C3]]):
            torsions[i, 2] = torsion_angle(coords[i, O5], coords[i, C5], coords[i, C4], coords[i, C3])

        # --- δ: C5'_i - C4'_i - C3'_i - O3'_i
        if all([mask[i, C5], mask[i, C4], mask[i, C3], mask[i, O3]]):
            torsions[i, 3] = torsion_angle(coords[i, C5], coords[i, C4], coords[i, C3], coords[i, O3])

        # --- ε: C4'_i - C3'_i - O3'_i - P_(i+1)
        if i < L-1:
            if all([mask[i, C4], mask[i, C3], mask[i, O3], mask[i+1, P]]):
                torsions[i, 4] = torsion_angle(coords[i, C4], coords[i, C3], coords[i, O3], coords[i+1, P])

        # --- ζ: C3'_i - O3'_i - P_(i+1) - O5'_(i+1)
        if i < L-1:
            if all([mask[i, C3], mask[i, O3], mask[i+1, P], mask[i+1, O5]]):
                torsions[i, 5] = torsion_angle(coords[i, C3], coords[i, O3], coords[i+1, P], coords[i+1, O5])

    return torsions

# represent geometry of robise sugar (not planar furanose)
def compute_pucker(coords, mask):
    """
    Approximate ribose pucker using angle(C3',C4',C5').
    Returns 0 = C2' endo (South), 1 = C3' endo (North)
    """
    L = coords.shape[0]
    pucker = np.full((L,), np.nan, dtype=np.float32)

    C5, C4, C3 = 4, 5, 6

    for i in range(L):
        if all([mask[i, C3], mask[i, C4], mask[i, C5]]):
            v1 = coords[i, C3] - coords[i, C4]
            v2 = coords[i, C5] - coords[i, C4]
            angle = np.degrees(
                np.arccos(
                    np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-8)
                )
            )
            # classify
            pucker[i] = 1 if angle < 115.0 else 0

    return pucker



# Process CIF and produce .npz/.pt datasets
def process_cif(cif_path: Path, out_dir: Path):
    pdb_id = cif_path.stem
    structure = parser.get_structure(pdb_id, cif_path)

    for model in structure:
        model_id = model.get_id()

        for chain in model:
            chain_id = chain.id

            result = extract_chain_data(chain)
            if result is None:
                continue  # skip non-canonical chains

            coords, mask, res_ids = result
            torsions = compute_torsions(coords, mask)
            pucker = compute_pucker(coords, mask)

            sample = {
                "coords": coords,
                "atom_names": BACKBONE_ORDER,
                "mask": mask,
                "torsions": torsions,
                "pucker": pucker,
                "res_ids": res_ids,
                "chain_id": chain_id,
                "pdb_id": pdb_id,
                "model_id": model_id,
            }

            # Choose either NPZ or PT format
            out_path_npz = out_dir / f"{pdb_id}_model{model_id}_chain{chain_id}.npz"
            np.savez_compressed(out_path_npz, **sample)

            # Or save as PyTorch
            out_path_pt = out_dir / f"{pdb_id}_model{model_id}_chain{chain_id}.pt"
            torch.save(sample, out_path_pt)

            print(f"Saved: {out_path_npz} and {out_path_pt}")

cif_files = [
    file_path for file_path in DATA_TRAINING.rglob(f'*.cif') 
    if file_path.is_file()
]

out_dir = DATA_TRAINING_BINARY

for index, cif_path in enumerate(cif_files):

    process_cif(cif_path, DATA_TRAINING_BINARY)
    print(f'[{index}/{len(cif_files)}]', end='\r', flush=True)
    sys.stdout.flush()
