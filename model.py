'''
Huge shoutout to ChatGPT for teaching me literally everything I know about pytorch and this project
'''
from torsion_to_cartesian import torsions_to_coords, dump_pdb

import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch import nn
from tqdm import tqdm
import numpy as np
import sys


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Run on GPU if avaliable, else CPU
BATCH_SIZE = 8 # change to maximize memory avaliable (careful thos)
LEARNING_RATE = 3e-6 # step size (3e-4)
EPOCHS = 999 
SEQ_LEN = 128 # # Number or residues, +/- depending on batch size (watch memory)
N_TORSIONS = 6 # alpha - zeta torsion angles
EMBEDDING_DIMENTION = 128 # We embed the residues into the embedding vector
TRANSFORMER_LAYERS = 4
TRANSFORMER_HEADS = 8 # Number of heads that can hold attention for each layer?
T_STEPS = 2000 # Number of steps of noise that is added 
BETA_START = 1e-4 # Noise scheduler (linear gradient starting at very small and ramping up to larger)
BETA_END = 2e-2 # Larger of two


def angles_to_sincos(angles):
    '''
    converts angles in radians of shape (..., N) -> (..., N*2) with sin/cos pairs 
    (instead of just radians [rad1, rad2, rad3, ...], it becomes [[rad_sin1, rad_sin2, ...],
                                                                   rad_cos1, rad_cos2, ...]]
    Something about perodicity of radian angles making for bad learning, and sin and cos of angles is better
    '''
    return np.stack([np.sin(angles), np.cos(angles)], axis=-1).reshape(*angles.shape[:-1], angles.shape[-1]*2)

def tensor_angle_to_sincos(tensor_angles):
    '''
    Same above but for tensor_angles
    '''
    sin = torch.sin(tensor_angles)
    cos = torch.cos(tensor_angles)
    return torch.cat([sin, cos], dim=-1)  # (..., 2*N)


class TorsionDataset(Dataset):
    def __init__(self, npz_paths, seq_len=SEQ_LEN, device="cpu"):
        self.files = list(Path(npz_paths).glob('*.npz'))
        self.seq_len = seq_len
        self.device = device

    def __len__(self):
        return len(self.files)

    def _load_file(self, path):
        data = np.load(path)
        tors = data['torsions'].astype(np.float32) # Forsing float32 to avoid 'RuntimeError: Could not infer dtype of numpy.float32', slicing shouldnt turn into dtype object
        mask = data['mask']
        # Per residue presence mask, residue is present if at least the main atoms exist 
        res_present = (~np.isnan(tors)).all(axis=-1)

        tors = tors[res_present]
        if tors.ndim != 2 or tors.shape[1] != N_TORSIONS:
            raise ValueError(f"Bad torsion shape {tors.shape} in file: {path}")

        return tors.astype(np.float32), res_present.astype(np.bool_)

    def __getitem__(self, idx):
        tors, _ = self._load_file(self.files[idx])
        L = tors.shape[0] # L here is the number of backbone atoms

        # Padding or truncating to seq_len (lop off last few residues or pad with nan to be 128 residues)
        if L >= self.seq_len:
            tors = tors[:self.seq_len]
            mask = np.ones((self.seq_len,), dtype=np.bool_)
        else:
            pad = np.full((self.seq_len - L, N_TORSIONS), np.nan, dtype=np.float32)
            tors = np.vstack([tors, pad])
            mask = np.concatenate([np.ones(L, dtype=np.bool_), np.zeros(self.seq_len-L, dtype=np.bool_)])

        tors_filled = np.nan_to_num(tors, nan=0.0) # Replace Nan in torsions with zeros
        sc = angles_to_sincos(tors_filled) # converting angles to sin/cos
        # sc = np.array(sc, dtype=np.float32, copy=True)

        if sc.ndim != 2 or sc.shape[1] != N_TORSIONS * 2:
            raise ValueError(f"sincos shape wrong: {sc.shape} for file {self.files[idx]}")

        return {
            'sincos': torch.tensor(sc, dtype=torch.float32).float(), # Shape of (seq_len, 12); 12 because 6 torsions * 2
            'torsions': torch.tensor(np.nan_to_num(tors, nan=0.0).astype(np.float32), dtype=torch.float32),
            'mask': torch.tensor(mask, dtype=torch.bool)
        }


        # return {
        #     'sincos': torch.from_numpy(sc).float(), # Shape of (seq_len, 12); 12 because 6 torsions * 2
        #     'torsions': torch.from_numpy(np.nan_to_num(tors, nan=0.0)).float(), # Shape of (seq_len, 6); raw radian angles if needed later
        #     'mask': torch.from_numpy(mask).bool(),
        # }


# Beta Delivery schedule
def linear_beta_schedule(timesteps, beta_start=BETA_START, beta_end=BETA_END):
    return torch.linspace(beta_start, beta_end, timesteps) # 1D tensor of `timesteps` numbers evenly spaced from `beta_end` to `beta_start`

# Figure out the significance of all these later
betas = linear_beta_schedule(T_STEPS).to(DEVICE) # Creates a tensor (T_STEPS, ...) of evenly spaced noise variances and moves the tensor to whatever device is specified
alphas = 1.0 - betas # resdual of betas, how much of the original survives; shape of (T_STEPS, ...
alpha_bars = torch.cumprod(alphas, dim=0) # Culmative product along timestep (research more later, important for sampling / denoising); alpha bars represents fraction of original that remains after adding noise for first T_STEPS steps; shape (T_STEPS, ...)
sqrt_alpha_bars = torch.sqrt(alpha_bars) # precomputing for forward diffusion (so we dont have to in training loop) 
sqrt_one_minus_alpha_bars = torch.sqrt(1 - alpha_bars) # TBH I have no idea why I do any of this stuff (aparently its the sqrt of the noise finction)

# FORWARD NOISING FINALLY
def q_sample(x0, t, noise=None):
    '''
    x0: tensor (Batch size, Sequence length, feature dimension [12 because sin/cos torsions]) original sin/cos embeddings
    t: tensor (batch size, ), int representing time steps
    noise: optional noise of the same shape
    Returns x_t: qrt(alpha_bar_t) * x0 + sqrt(1-alpha_bar_t) * eps <- forward diffusion equation (I have no idea how it works)
    '''
    if noise is None:
        noise = torch.randn_like(x0) # produces tensor with same size, dtype, and device, filled with noise from random dist

    a_bar = sqrt_alpha_bars[t].view(-1, 1, 1) # Gives shape of (Batch size, 1, 1) (stacks it into a line sorta?)
    b_bar = sqrt_one_minus_alpha_bars[t].view(-1, 1, 1)
    xt = a_bar * x0 + b_bar * noise
    return xt, noise # Returning xt and the noise applied

# DENOISER
class TorsionDenoiser(nn.Module):
    def __init__(self, seq_len=SEQ_LEN, d_model=EMBEDDING_DIMENTION, n_layers=TRANSFORMER_LAYERS, n_heads=TRANSFORMER_HEADS, input_dim=12):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model) # input porjection, turn raw 12 dimention per residue to larger embedding (d_model) (Batch size, num residues, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model)) # Transformers dont know order of residues? 
        encoder_layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4*d_model, activation='gelu') # Main part of denoiser, (Gaussian Error Linear Unit), residues may attend and share info to others this way
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Timestep stuff 
        # Sequential is a way to stack layers, feeding into one another
        self.time_mlp = nn.Sequential( 
            nn.Linear(1, d_model), 
            nn.SiLU(),
            nn.Linear(d_model, d_model)
        ) # Shape is (B, d_model), then bradcast across all residues

        self.out_proj = nn.Linear(d_model, input_dim) # converting back to sin/cos of torsions 

    def forward(self, x, t):
        '''
        x: (Batch size, Number of residues, input_dim) aka the noisy sin cos
        t: (batch size, ), intiger timesteps
        returns: predicted x0_hat (Batch size, L, input_dim)
        '''
        B, L, _ = x.shape # Batch size, Number or residues, and input dim
        h = self.input_proj(x) + self.pos_emb[:, :L, :] # (B,L,d_model)
        t = t.float().view(B, 1) / float(T_STEPS) # normalizing time steps from 0 - 1
        t_emb = self.time_mlp(t.unsqueeze(-1)) # (B, 1) -> (B, 1, 1) -> (B, 1, d_model)
        h = h + t_emb

        # Transformer expects (L, B, d_model)
        h = self.transformer(h.permute(1, 0, 2))
        h = h.permute(1,0,2)
        out = self.out_proj(h)
        return out

# Loss function between predicted and true x0
def p_losses(denoiser, x0, t):
    '''
    x0: (B,L,D) original sincos
    t: (B,) timesteps
    returns: loss scalar and predicted x0_hat (predicted original data)
    '''
    x_t, eps = q_sample(x0, t) # Sample x_t and esp used
    # Predict x0_hat from x_t
    eps_pred = denoiser(x_t, t) # model predicts original x0 here (or predicts noise)
    loss = nn.MSELoss()(eps_pred, x0) # MSELoss returns a loss function of which we pass the predicted original and the actal original
    return loss, eps_pred

# Training
def collate_fn(batch): # will be passed to the dataloader, every time __getitem__ is called a list (aka batch) will be produced and collate_fn into a single tensor
    # Batch is given as a list of dicts
    sincos = torch.stack([item['sincos'] for item in batch], dim=0) # (B, L, D); takes list of tensors and stacks them along a new dimention B = len(batch)
    mask = torch.stack([item['mask'] for item in batch], dim=0) # (B, L)
    return {'sincos': sincos.to(DEVICE), 'mask': mask.to(DEVICE)} # moves tensor to device (GPU or CPU)

def train(dataset_dir, out_ckpt_dir):
    dataset = TorsionDataset(dataset_dir) # Initiates dataset we made earlier, will load single example from dataset_dir (.npz files)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, drop_last=True) # yeilds batches (using collate_fn) from dataset; iterator, shuffle helps avoid bias; drop last if dataset is not divisable by batch size (keep batch size conastant)
    model = TorsionDenoiser().to(DEVICE) # containts paramaters such as weights and biases, move model to device (each parameter is a torch.nn.Parameter)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE) # Adamm optimizer, will update model parameters using gradients based on backpropogation
    out_ckpt_dir = Path(out_ckpt_dir)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True) # Dump model weights somewhere

    for epoch in range(EPOCHS):
        model.train() # Sets stuff to training mode
        pbar = tqdm(loader, desc=f'Epoch {epoch}') # wraps an iterable to show a progress bar in output (will need to flush when we run on slurm later); So sick im so using this later
        total_loss = 0.0

        for batch in pbar: # Each gives on batch produced by the dataloader (collate_fn); (batch is the dict returned by collate_fn)
            x0 = batch['sincos'] # shape of (B, L, 12)
            B = x0.shape[0] # batch size
            t = torch.randint(0, T_STEPS, (B,), device=DEVICE, dtype=torch.long) # long is required for indexing precomputed schedules for some reason
            loss, _ = p_losses(model, x0, t) # impliments the loss function 
            opt.zero_grad() # sets grad of all params to zero (torch accumilates grads by default), will have grads from previous backwards passes
            loss.backward() # automatic differentiation computes gradients of loss (whatever that means) (loss.backward traverses dynamic computation graph, but backwards applying the chain rule???!)
            opt.step() # update weights
            total_loss += loss.item() # converts 1 element tensor to python scalar (dont use this for further comp on GPU, just logging)
            pbar.set_postfix({'loss': total_loss / (pbar.n + 1e-12)}) # just updating progress bar, + 1e-12 to avoid division by zero
            sys.stdout.flush() # Make sure progress can update every batch
        # Saving checkpoint
        torch.save(model.state_dict(), out_ckpt_dir / f'denoiser_epoch{epoch}.pt') # pickles and saves model state to disk (load with model.load_state_dict(path))
        sys.stderr.write(f'Epoch {epoch}: Saved {out_ckpt_dir / f"denoiser_epoch{epoch}.pt"}\n') # Writing to stderr because its default behavior of tqdm
    return model

# REVERSE DIFFFUOONs
@torch.no_grad() # oooooh fancy decorator; dont track gradients (we arent training anymore)
def sample(model, seq_len=SEQ_LEN, device=DEVICE, num_samples=4):
    model.eval() # Evaluation mode
    out = []
    for _ in range(num_samples):
        # start from pure Gaussean noise in sincos space
        x_t = torch.randn((1, seq_len, N_TORSIONS*2), device=device) # (B=1, L residues, D = 2*N_torsions)
        for tstep in reversed(range(T_STEPS)): # T_STEP -> T_STEP-1 -> T_STEP-2 -> T_STEP-3 -> ... -> 0
            t = torch.tensor([tstep], device=device, dtype=torch.long) # turning timestep into a tensor (long for gpu)
            # predicting x0
            x0_pred = model(x_t, t) # DDPM paramaterization predict x_0 rather than noise (unlike leading models such as RFDiffusion)
            # Retreiving scalar diffusion parameters
            a_t = alphas[tstep] # noise added at each step
            a_bar_t = alpha_bars[tstep] # how much of original survives
            beta_t = betas[tstep] # cumulative noise retention (represents fraction of original that remains after adding noise)
            sqrt_a_t_inv = 1.0 / torch.sqrt(a_t) 
            # finding eps (og DDPM sampline equation needs eps not x0)
            eps_pred = (x_t - torch.sqrt(a_bar_t) * x0_pred) / (torch.sqrt(1 - a_bar_t) + 1e-8)
            if tstep > 0:
                noise = torch.randn_like(x_t) # noise in shape and character of x_t
            else:
                noise = torch.zeros_like(x_t) # last diffusion step, dont add noise (clean sample at t=0)
            # Compute x_(t-1) {implementation of the DDPM posterior mean formula} - Research later more 
            coef1 = torch.sqrt(alphas[tstep])  # sqrt(alpha_t)
            coef2 = (betas[tstep] / torch.sqrt(1 - alpha_bars[tstep])) # A scalar value
            x_t = coef1 * ( (x_t - coef2 * eps_pred) / torch.sqrt(1.0 - betas[tstep]) ) + torch.sqrt(betas[tstep]) * noise
        out.append(x_t.cpu().numpy()) # FINAL x0-ish OUTPUT (in sincos space)
    return np.array(out) # return all samples; shape of (num_samples, 1, seq_len, D)

def load_model_weights(checkpoint_path):
    '''
    checkpoint_path: path to specific model weights
    '''
    model = TorsionDenoiser().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint))
    return model 

# helper for reconstructing torsion to model
def sincos_to_angles(sincos):
    # sincos shape (..., 2*N)
    D2 = sincos.shape[-1]
    N = D2 // 2
    sin = sincos[..., :N]
    cos = sincos[..., N:]
    angles = torch.atan2(sin, cos)
    return angles  # radians

# Run that ho
if __name__ == '__main__':
    ROOT = Path(__file__).parent;
    DATA = ROOT / 'database' ; assert DATA.exists()
    TRAINING_DATA = DATA / 'rna3db-mmcifs' / 'train_set_binary'; assert TRAINING_DATA.exists()
    CHECKPOINTS_PATH = DATA / 'model_weights'; assert CHECKPOINTS_PATH.exists()
    DESIGN_OUT = ROOT / 'outputs'

    # 1 - Training
    # model = train(TRAINING_DATA, CHECKPOINTS_PATH)

    # 1.5 - Load Model From Checkpoint
    checkpoint = CHECKPOINTS_PATH / 'denoiser_epoch254.pt'
    model = load_model_weights(checkpoint)

    # 2 - Sample
    samples = sample(model, seq_len=SEQ_LEN, num_samples=5)
    
    # 3 - Convert cossin angles and rebuild structure
    samples_t = torch.tensor(samples, dtype=torch.float32).squeeze(1)  # (num_samples, seq_len, D)
    for i, sc in enumerate(samples_t):
        # SAVE SAMPLES OR OTHER MODEL DATA TOO
        # TRY TO GET TRJECTORIES

        out = DESIGN_OUT / f'sample_{i}.pdb'
        # coords, atom_names = torsions_to_coords(sc)

        coords_per_residue, atom_names = torsions_to_coords(sc)
        dump_pdb(coords_per_residue, atom_names, filename=out)
        print("Wrote: ", out)
        break
