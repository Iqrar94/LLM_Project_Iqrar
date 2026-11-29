"""
Block-Sparse Featurizers (BSF) for Language Models.
Lifts the unit of sparsity from 1D directions to b-dimensional concept blocks.
Implements:
1. Vanilla BSF (Block Top-K with free encoder/decoder)
2. Grassmannian BSF (Tied orthonormal frames via QR)
3. Group Lasso BSF (Block JumpReLU with learned per-block thresholds and STE)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, Union
from pathlib import Path


def block_topk(block_norms: torch.Tensor, l0: int) -> torch.Tensor:
    """
    Per-sample block TopK projection: keeps the l0 blocks of largest L2 norm.
    Returns:
        mask: binary tensor of shape [N, n_groups] with exactly l0 ones per row.
    """
    if l0 < 0:
        raise ValueError("l0 must be non-negative.")
    if l0 == 0:
        return torch.zeros_like(block_norms)
    if l0 >= block_norms.size(-1):
        return torch.ones_like(block_norms)
    idx = block_norms.topk(l0, dim=-1).indices
    return torch.zeros_like(block_norms).scatter_(-1, idx, 1.0)


def unit_block_atoms(W: torch.Tensor, n_groups: int, group_size: int, eps: float = 1e-8) -> torch.Tensor:
    """Normalize each concept block atom in the decoder to unit L2 norm."""
    # W is [(n_groups * group_size), d]
    Wb = W.reshape(n_groups, group_size, W.shape[-1])
    norms = Wb.norm(dim=2, keepdim=True).clamp_min(eps)
    Wb_normed = Wb / norms
    return Wb_normed.reshape(n_groups * group_size, W.shape[-1])


class LanguageBSF(nn.Module):
    """
    Base class for Block-Sparse Featurizers on language representations.
    Inputs: x [N, d]
    Codes: z [N, n_groups, group_size]
    Outputs: x_hat [N, d]
    """
    def __init__(self, d: int, n_groups: int, group_size: int = 3):
        super().__init__()
        if d <= 0 or n_groups <= 0 or group_size <= 0:
            raise ValueError("d, n_groups, and group_size must be positive.")
        if group_size > d:
            raise ValueError("group_size cannot exceed the input dimension.")
        self.d = d
        self.n_groups = n_groups
        self.group_size = group_size
        self.b_dec = nn.Parameter(torch.zeros(d))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decoder_atoms(self) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode z [N, n_groups, group_size] -> x_hat [N, d]."""
        z = z.to(device=self.b_dec.device, dtype=self.b_dec.dtype)
        z_flat = z.reshape(z.shape[0], self.n_groups * self.group_size)
        return z_flat @ self.decoder_atoms() + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def atoms(self) -> torch.Tensor:
        """Return decoder atoms shaped [n_groups, group_size, d]."""
        W = self.decoder_atoms().detach()
        return W.reshape(self.n_groups, self.group_size, self.d)

    def get_decoder(self) -> np.ndarray:
        """Return flat decoder matrix [(n_groups * group_size), d]."""
        return self.decoder_atoms().detach().cpu().float().numpy()

    def normalize_decoder(self):
        """Normalize decoder atoms to unit sphere."""
        if hasattr(self, "W_dec"):
            with torch.no_grad():
                self.W_dec.data.copy_(
                    unit_block_atoms(self.W_dec.data, self.n_groups, self.group_size)
                )

    def loss(self, x: torch.Tensor, target: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        target = x if target is None else target
        x_hat, z = self.forward(x)
        recon_mse = F.mse_loss(x_hat, target)
        
        # Block sparsity (number of active blocks per token)
        block_norms = z.norm(dim=-1) # [N, n_groups]
        l0 = (block_norms > 1e-6).float().sum(dim=-1).mean().item()
        
        return recon_mse, {
            "loss": recon_mse.item(),
            "recon_mse": recon_mse.item(),
            "l0": l0
        }


class VanillaBSF(LanguageBSF):
    """
    Vanilla BSF: Free linear encoder and decoder with Block Top-K sparsity.
    Lifted from 1D TopK SAE to b-dimensional concept blocks.
    """
    def __init__(self, d: int, n_groups: int, group_size: int = 3, l0: int = 4):
        super().__init__(d, n_groups, group_size)
        if l0 < 0:
            raise ValueError("l0 must be non-negative.")
        self.l0 = l0
        
        # Decoder weights
        W_init = unit_block_atoms(torch.randn(n_groups * group_size, d), n_groups, group_size)
        self.W_dec = nn.Parameter(W_init)
        
        # Free encoder weights and bias
        self.W_enc = nn.Parameter(W_init.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(n_groups * group_size))

    def decoder_atoms(self) -> torch.Tensor:
        return self.W_dec

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device=self.b_dec.device, dtype=self.b_dec.dtype)
        # Centering with decoder bias
        x_c = x - self.b_dec
        a = x_c @ self.W_enc + self.b_enc
        a_blocks = a.reshape(-1, self.n_groups, self.group_size)
        
        # Block Top-K projection
        mask = block_topk(a_blocks.norm(dim=-1), self.l0) # [N, G]
        return a_blocks * mask.unsqueeze(-1)


class GrassmannianBSF(LanguageBSF):
    """
    Grassmannian BSF: Concepts are orthonormal b-frames D_g.
    Encoder is tied to D_g^T with a learned per-concept scaling gamma_g
    (or, with ``untied_encoder``, a free linear map initialised at the frames).
    Frames are strictly orthonormal via continuous QR projection.
    """
    def __init__(self, d: int, n_groups: int, group_size: int = 3, l0: int = 4,
                 untied_encoder: bool = False):
        super().__init__(d, n_groups, group_size)
        if l0 < 0:
            raise ValueError("l0 must be non-negative.")
        self.l0 = l0

        # Initial random orthonormal frames [n_groups, d, group_size]
        B = torch.randn(n_groups, d, group_size)
        B, _ = torch.linalg.qr(B)
        self.B_raw = nn.Parameter(B)

        # Per-concept learned gain gamma
        self.gamma = nn.Parameter(torch.ones(n_groups))

        self.untied_encoder = untied_encoder
        if untied_encoder:
            self.W_enc = nn.Parameter(self.decoder_atoms().detach().t().clone())
            self.b_enc = nn.Parameter(torch.zeros(n_groups * group_size))

    def init_from_data(self, x: torch.Tensor):
        """Initialise each frame from ``group_size`` random centred data points."""
        with torch.no_grad():
            xc = x.to(self.b_dec.device, self.b_dec.dtype) - self.b_dec
            n = xc.shape[0]
            cols = torch.randint(0, n, (self.n_groups, self.group_size), device=xc.device)
            B = xc[cols].permute(0, 2, 1)  # [G, d, b]
            B = B + 1e-4 * torch.randn_like(B)
            B, _ = torch.linalg.qr(B)
            self.B_raw.data.copy_(B)
            if self.untied_encoder:
                self.W_enc.data.copy_(self.decoder_atoms().t())

    def decoder_atoms(self) -> torch.Tensor:
        # Orthonormal frames via QR
        B, _ = torch.linalg.qr(self.B_raw)
        return B.permute(0, 2, 1).reshape(self.n_groups * self.group_size, self.d)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device=self.b_dec.device, dtype=self.b_dec.dtype)
        x_c = x - self.b_dec
        if self.untied_encoder:
            proj = x_c @ self.W_enc + self.b_enc
        else:
            proj = x_c @ self.decoder_atoms().t()  # tied projection
        z = proj.reshape(-1, self.n_groups, self.group_size)

        # Scale by per-concept gamma
        z = z * self.gamma[None, :, None]

        # Block Top-K
        mask = block_topk(z.norm(dim=-1), self.l0)
        return z * mask.unsqueeze(-1)

    def normalize_decoder(self):
        # Orthonormality is guaranteed by QR decomposition in decoder_atoms
        pass


class AffineGrassmannianBSF(GrassmannianBSF):
    """
    Affine Grassmannian BSF: each block is an affine patch  mu_g + span(D_g).

    Curved manifolds are poorly covered by linear subspaces through the origin;
    a per-block centre mu_g lets each active block model a local tangent patch
    (a piecewise-affine approximation). The centre is a decoder offset of the
    block, not an extra active atom. With ``untied_encoder`` the selection
    projection is a free linear map initialised at the decoder frame.
    """
    def __init__(self, d: int, n_groups: int, group_size: int = 3, l0: int = 4,
                 untied_encoder: bool = False):
        super().__init__(d, n_groups, group_size, l0, untied_encoder=False)
        self.mu = nn.Parameter(torch.zeros(n_groups, d))
        self.untied_encoder = untied_encoder
        if untied_encoder:
            self.W_enc = nn.Parameter(self.decoder_atoms().detach().t().clone())

    def init_centres(self, x: torch.Tensor):
        """Initialise block centres at random training points (minus b_dec)."""
        with torch.no_grad():
            idx = torch.randperm(x.shape[0])[: self.n_groups]
            if idx.numel() < self.n_groups:
                idx = torch.randint(0, x.shape[0], (self.n_groups,))
            self.mu.data.copy_(x[idx].to(self.mu.device, self.mu.dtype) - self.b_dec)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device=self.b_dec.device, dtype=self.b_dec.dtype)
        x_c = x - self.b_dec
        atoms = self.decoder_atoms()
        enc = self.W_enc if self.untied_encoder else atoms.t()
        centre = torch.einsum("gd,gbd->gb", self.mu, atoms.reshape(self.n_groups, self.group_size, self.d))
        if self.untied_encoder:
            centre = (self.mu.unsqueeze(1) * enc.t().reshape(self.n_groups, self.group_size, self.d)).sum(-1)
        proj = (x_c @ enc).reshape(-1, self.n_groups, self.group_size) - centre.unsqueeze(0)
        z = proj * self.gamma[None, :, None]
        mask = block_topk(z.norm(dim=-1), self.l0)
        return z * mask.unsqueeze(-1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = z.to(device=self.b_dec.device, dtype=self.b_dec.dtype)
        active = (z.norm(dim=-1) > 0).to(z.dtype)  # [N, G]
        z_flat = z.reshape(z.shape[0], self.n_groups * self.group_size)
        return z_flat @ self.decoder_atoms() + active @ self.mu + self.b_dec


class BlockJumpReLUFunction(torch.autograd.Function):
    """Straight-Through Estimator (STE) for Block JumpReLU gate."""
    @staticmethod
    def forward(ctx, block_norms, theta, bandwidth):
        ctx.save_for_backward(block_norms, theta)
        ctx.bandwidth = float(bandwidth)
        return (block_norms > theta).to(block_norms.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        block_norms, theta = ctx.saved_tensors
        bw = ctx.bandwidth
        diff = block_norms - theta
        # Gaussian pseudo-derivative kernel
        kernel_grad = torch.exp(-0.5 * (diff / bw) ** 2) / (math.sqrt(2 * math.pi) * bw)
        g = grad_output * kernel_grad
        return g, -g.sum(dim=0), None


class GroupLassoBSF(LanguageBSF):
    """
    Group Lasso BSF: Signed JumpReLU per-block gate with learned threshold theta_g.
    Dual ascent on target L0 constraint ensures precise sparsity control without manual penalty tuning.
    """
    def __init__(
        self,
        d: int,
        n_groups: int,
        group_size: int = 3,
        target_l0: int = 4,
        bandwidth: float = 0.25,
        coef: float = 1e-2,
        dual_lr: float = 3e-2
    ):
        super().__init__(d, n_groups, group_size)
        if not 0 <= target_l0 <= n_groups:
            raise ValueError("target_l0 must be between zero and n_groups.")
        if bandwidth <= 0:
            raise ValueError("bandwidth must be positive.")
        if coef <= 0:
            raise ValueError("coef must be positive.")
        if dual_lr < 0:
            raise ValueError("dual_lr must be non-negative.")
        self.target_l0 = float(target_l0)
        self.bandwidth = float(bandwidth)
        self.dual_lr = dual_lr
        
        W_init = unit_block_atoms(torch.randn(n_groups * group_size, d), n_groups, group_size)
        self.W_dec = nn.Parameter(W_init)
        self.W_enc = nn.Parameter(W_init.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(n_groups * group_size))
        
        # Learned raw theta parameters
        self.raw_theta = nn.Parameter(torch.zeros(n_groups))
        self.register_buffer("log_lambda", torch.tensor(math.log(coef)))

    def theta(self) -> torch.Tensor:
        return F.softplus(self.raw_theta)

    def decoder_atoms(self) -> torch.Tensor:
        return self.W_dec

    def _block_activations_and_gate(self, x: torch.Tensor):
        x = x.to(device=self.b_dec.device, dtype=self.b_dec.dtype)
        x_c = x - self.b_dec
        a = x_c @ self.W_enc + self.b_enc
        a_blocks = a.reshape(-1, self.n_groups, self.group_size)
        norms = a_blocks.norm(dim=-1)
        gate = BlockJumpReLUFunction.apply(norms, self.theta(), self.bandwidth)
        return a_blocks, gate

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        a_blocks, gate = self._block_activations_and_gate(x)
        return a_blocks * gate.unsqueeze(-1)

    def loss(self, x: torch.Tensor, target: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        target = x if target is None else target
        a_blocks, gate = self._block_activations_and_gate(x)
        z = a_blocks * gate.unsqueeze(-1)
        x_hat = self.decode(z)
        recon_mse = F.mse_loss(x_hat, target)
        expected_l0 = gate.sum(dim=-1).mean()
        active_l0 = (z.norm(dim=-1) > 1e-6).float().sum(dim=-1).mean()
        l0_err = expected_l0 - self.target_l0
        lambda_val = torch.exp(self.log_lambda)
        total_loss = recon_mse + lambda_val * l0_err

        with torch.no_grad():
            self.log_lambda.add_(self.dual_lr * l0_err.detach())
            self.log_lambda.clamp_(-10.0, 5.0)
            
        return total_loss, {
            "loss": total_loss.item(),
            "recon_mse": recon_mse.item(),
            "l0": active_l0.item(),
            "lambda": lambda_val.item()
        }


def train_bsf(
    model: LanguageBSF,
    x: torch.Tensor,
    epochs: int = 30,
    lr: float = 4e-4,
    batch_size: int = 128,
    snr: float = 0.05,
    device: Optional[str] = None,
    log_every: int = 5,
    init_bias: bool = True,
    cosine: bool = False,
) -> LanguageBSF:
    """
    Train any of the 3 BSF variants on language representations x [N, d].
    """
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != model.d:
        raise ValueError(f"x must be a non-empty [n_samples, {model.d}] tensor.")
    if epochs <= 0 or batch_size <= 0 or log_every <= 0 or lr <= 0:
        raise ValueError("epochs, batch_size, log_every, and lr must be positive.")
    if snr < 0:
        raise ValueError("snr must be non-negative.")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    x_tensor = x.to(dtype=torch.float32)
    if init_bias:
        # Centre on the data mean (as PCA / SAE baselines do) instead of zero.
        with torch.no_grad():
            model.b_dec.data.copy_(x_tensor.mean(dim=0).to(model.b_dec.device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01) if cosine else None
    
    n_samples = x_tensor.size(0)
    
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_samples)
        total_loss = 0.0
        n_batches = 0
        
        for i in range(0, n_samples, batch_size):
            batch_idx = perm[i:i + batch_size]
            xb = x_tensor[batch_idx].to(dev)
            
            # Denoising corruption if snr > 0
            if snr > 0:
                noise = torch.randn_like(xb) * (snr * xb.std().clamp_min(1e-4))
                xb_in = xb + noise
            else:
                xb_in = xb
                
            optimizer.zero_grad()
            loss, _ = model.loss(xb_in, target=xb)
            loss.backward()
            optimizer.step()
            
            model.normalize_decoder()
            total_loss += loss.item()
            n_batches += 1
        if scheduler is not None:
            scheduler.step()
            
        if epoch == 1 or epoch == epochs or epoch % log_every == 0:
            model.eval()
            with torch.no_grad():
                test_x = x_tensor.to(dev)
                x_hat, z = model(test_x)
                ss_res = (test_x - x_hat).pow(2).sum().item()
                ss_tot = (test_x - test_x.mean(dim=0, keepdim=True)).pow(2).sum().item()
                r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
                block_norms = z.norm(dim=-1)
                l0 = (block_norms > 1e-6).float().sum(dim=-1).mean().item()
                dead = int((block_norms.sum(dim=0) < 1e-6).sum().item())
            print(f"[BSF ({model.__class__.__name__}) Epoch {epoch:2d}/{epochs}] Loss: {total_loss/n_batches:.5f} | R2: {r2:.4f} | L0: {l0:.1f} | Dead: {dead}/{model.n_groups}")
            
    return model


def load_bsf(path: Union[str, Path], device: Optional[str] = None) -> LanguageBSF:
    """Load a checkpoint written by ``train_bsf.py``."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Expected a checkpoint with state_dict and model_config.")
    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing model_config.")
    variant = config.get("variant")
    if variant not in {"vanilla", "grassmannian", "group-lasso"}:
        raise ValueError(f"Unknown BSF variant: {variant!r}.")

    common = {
        "d": int(config["d"]),
        "n_groups": int(config["n_groups"]),
        "group_size": int(config["group_size"]),
    }
    if variant == "vanilla":
        model = VanillaBSF(**common, l0=int(config["l0"]))
    elif variant == "grassmannian":
        model = GrassmannianBSF(**common, l0=int(config["l0"]))
    else:
        model = GroupLassoBSF(**common, target_l0=int(config["l0"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
