import numpy as np
import torch

# ================================================================
# Helper functions
# ================================================================

def sincos_to_torsions(t12):
    """Convert (sin,cos)*6 to 6 torsions (radians)."""
    s = t12[:, :6]
    c = t12[:, 6:]
    return torch.atan2(s, c)  # shape (N, 6)

def place_atom(a, b, c, bond, angle_deg, torsion_rad):
    """
    Place point D with:
      bond length BC->D
      angle B-C-D
      torsion A-B-C-D
    """
    angle = np.deg2rad(angle_deg)

    # 1. Vector c->b defines local -z
    cb = b - c
    e1 = cb / np.linalg.norm(cb)

    # 2. Vector c->a defines plane
    ca = a - c
    proj = e1 * np.dot(ca, e1)
    n = ca - proj
    if np.linalg.norm(n) < 1e-8:
        n = np.cross(e1, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(n) < 1e-8:
            n = np.cross(e1, np.array([0.0, 1.0, 0.0]))
    e2 = n / np.linalg.norm(n)

    # 3. Complete right-handed frame
    e3 = np.cross(e1, e2)

    # 4. Place atom in local frame
    d = (
        c
        + bond * (
            -np.cos(angle) * e1
            + np.sin(angle) * (np.cos(torsion_rad) * e2 + np.sin(torsion_rad) * e3)
        )
    )

    return d

# ================================================================
# Backbone geometry
# ================================================================

IDEAL_BONDS = [
    1.60,  # P–O5'
    1.43,  # O5'–C5'
    1.52,  # C5'–C4'
    1.52,  # C4'–C3'
    1.42   # C3'–O3'
]

# IDEAL_ANGLES = [
#     120.0,  # P–O5'–C5'
#     110.0,  # O5'–C5'–C4'
#     108.0,  # C5'–C4'–C3'
#     111.0   # C4'–C3'–O3'
# ]

IDEAL_ANGLES = [
    120.0,  # P–O5'–C5'
    70.0,  # O5'–C5'–C4'
    72,  # C5'–C4'–C3'
    69.0   # C4'–C3'–O3'
]

ATOM_NAMES = ["P", "O5'", "C5'", "C4'", "C3'", "O3'"]

# ================================================================
# Build one residue
# ================================================================

def build_residue_coords(torsions):
    """torsions: tensor of length 6 (radians)"""
    τ = torsions.cpu().numpy()
    coords = []

    # First three atoms: fixed starting geometry
    P = np.array([0.0, 0.0, 0.0])
    coords.append(P)

    O5 = np.array([IDEAL_BONDS[0], 0.0, 0.0])
    coords.append(O5)

    angle = np.deg2rad(IDEAL_ANGLES[0])
    C5 = np.array([
        O5[0] - IDEAL_BONDS[1] * np.cos(angle),
        O5[1] + IDEAL_BONDS[1] * np.sin(angle),
        0.0
    ])
    coords.append(C5)

    # Place remaining atoms C4', C3', O3'
    for i, (bond, angle_deg, torsion_rad) in enumerate(zip(IDEAL_BONDS[2:], IDEAL_ANGLES[1:], τ[1:])):
    # last three atoms in coords
        a, b, c = coords[-3], coords[-2], coords[-1]
        d = place_atom(a, b, c, bond, angle_deg, torsion_rad)
        coords.append(d)

        bond = IDEAL_BONDS[i]
        angle_deg = IDEAL_ANGLES[i - 1]
        torsion_rad = τ[i - 2]

        d = place_atom(a, b, c, bond, angle_deg, torsion_rad)
        coords.append(d)

    return np.array(coords)

# ================================================================
# Build full RNA coordinates
# ================================================================

# ================================================================
# Build full RNA coordinates (fixed)
# ================================================================

def torsions_to_coords(t12):
    """
    Convert a tensor of sin/cos torsions (N_residues x 12) to full 3D coordinates.
    First P at origin; subsequent residues attached to previous O3'.
    """
    tors_all = sincos_to_torsions(t12)  # shape (N, 6)
    all_coords = []
    prev_atoms = None  # store last 3 atoms for Z-matrix placement

    for i in range(tors_all.shape[0]):
        τ = tors_all[i].cpu().numpy()
        coords = []

        if i == 0:
            # First residue: fixed starting geometry
            P = np.array([0.0, 0.0, 0.0])
            coords.append(P)
            O5 = np.array([IDEAL_BONDS[0], 0.0, 0.0])
            coords.append(O5)
            angle = np.deg2rad(IDEAL_ANGLES[0])
            C5 = np.array([
                O5[0] - IDEAL_BONDS[1] * np.cos(angle),
                O5[1] + IDEAL_BONDS[1] * np.sin(angle),
                0.0
            ])
            coords.append(C5)
        else:
            # Attach P of new residue to previous O3'
            # Use last three atoms of previous residue as reference
            a, b, c = prev_atoms[-3], prev_atoms[-2], prev_atoms[-1]
            bond = IDEAL_BONDS[0]  # P–O3' distance
            angle_deg = IDEAL_ANGLES[0]
            torsion_rad = τ[0]
            P = place_atom(a, b, c, bond, angle_deg, torsion_rad)
            coords.append(P)

            # O5'
            a, b, c = prev_atoms[-2], prev_atoms[-1], P
            bond = IDEAL_BONDS[0]
            angle_deg = IDEAL_ANGLES[0]
            torsion_rad = τ[1]
            O5 = place_atom(a, b, c, bond, angle_deg, torsion_rad)
            coords.append(O5)

            # C5'
            a, b, c = prev_atoms[-1], P, O5
            bond = IDEAL_BONDS[1]
            angle_deg = IDEAL_ANGLES[1]
            torsion_rad = τ[2]
            C5 = place_atom(a, b, c, bond, angle_deg, torsion_rad)
            coords.append(C5)

        # Place remaining atoms C4', C3', O3'
        for j, (bond, angle_deg, torsion_rad) in enumerate(zip(IDEAL_BONDS[2:], IDEAL_ANGLES[1:], τ[3:])):
            a, b, c = coords[-3], coords[-2], coords[-1]
            d = place_atom(a, b, c, bond, angle_deg, torsion_rad)
            coords.append(d)

        prev_atoms = coords  # save for next residue
        all_coords.append(coords)

    return all_coords, ATOM_NAMES


# ================================================================
# PDB writing
# ================================================================

def dump_pdb(coords_per_residue, atom_names, filename="rna.pdb"):
    """
    coords_per_residue: list of arrays, each of shape (num_atoms, 3)
    atom_names: list of strings (if same for all residues)
                or list of lists (different per residue)
    """
    atom_names = atom_names * len(coords_per_residue)
    with open(filename, "w") as f:
        atom_i = 1
        for res_i, coords in enumerate(coords_per_residue, start=1):
            # Support both formats for atom_names
            if isinstance(atom_names[0], list) or isinstance(atom_names[0], tuple):
                names = atom_names[res_i-1]  # per-residue atom names
            else:
                names = atom_names  # same for all residues

            for atom_name, (x, y, z) in zip(names, coords):
                f.write(
                    "ATOM  {:5d} {:<4s} {:<3s} A{:4d}    "
                    "{:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n".format(
                        atom_i, atom_name, "RNA", res_i, x, y, z
                    )
                )
                atom_i += 1
        f.write("END\n")


# ================================================================
# Example usage
# ================================================================

if __name__ == "__main__":
    # Example: 2 residues, 6 torsions each
    N_residues = 2
    angles_deg = torch.tensor([
        [60, 120, 90, 180, 45, 30],
        [90, 45, 135, 60, 120, 90]
    ], dtype=torch.float32)

    # Convert degrees -> radians, then to sin/cos
    angles_rad = angles_deg * np.pi / 180.0
    sin_vals = torch.sin(angles_rad)
    cos_vals = torch.cos(angles_rad)
    t12 = torch.cat([sin_vals, cos_vals], dim=1)  # shape (N,12)

    # Build coordinates and write PDB
    coords_per_residue, atom_names = torsions_to_coords(t12)
    dump_pdb(coords_per_residue, atom_names, filename="example_rna.pdb")

    print("PDB file 'example_rna.pdb' written with first P at [0,0,0].")
