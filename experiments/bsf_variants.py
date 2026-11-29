"""Stage 7/8 models and the ONE training loop shared by every dictionary method (equal steps and batch size).

local    = AffineGrassmannianBSF (one centre per block).
adaptive = mixed block sizes; each sample greedily spends k active dims on blocks ranked by ||z||^2 / size^alpha.
"""
import numpy as np
import torch
import torch.nn.functional as F

from concept_manifolds.bsf import GrassmannianBSF, AffineGrassmannianBSF, LanguageBSF
from saes import BatchTopKSAE
from experiments.common import fve, pca_dirs


def orthonormal(B):
    """Orthonormalise the columns of [G, d, b] frames by two-pass Gram-Schmidt.

    Same frames as torch.linalg.qr up to column signs (which cancel in a tied-encoder BSF), but built from plain
    tensor ops: batched QR of many tiny matrices is very slow on the GPU.
    """
    cols = []
    for j in range(B.shape[2]):
        v = B[:, :, j]
        for _ in range(2):
            if cols:
                Q = torch.stack(cols, 2)
                v = v - torch.einsum("gdi,gi->gd", Q, torch.einsum("gdi,gd->gi", Q, v))
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
        cols.append(v)
    return torch.stack(cols, 2)


class _FastFrames:
    def decoder_atoms(self):
        return orthonormal(self.B_raw).permute(0, 2, 1).reshape(self.n_groups * self.group_size, self.d)


class FastGrassmannianBSF(_FastFrames, GrassmannianBSF):
    pass


class FastAffineBSF(_FastFrames, AffineGrassmannianBSF):
    pass


def greedy_take(sz, k):
    """Greedy knapsack over ranked block sizes [n, G], vectorised over samples.

    Runs in NumPy on the CPU (many tiny integer ops); a TorchScript version hung on the GPU.
    """
    a = sz.cpu().numpy()
    left = np.full(a.shape[0], k, dtype=a.dtype)
    take = np.zeros(a.shape, dtype=bool)
    for j in range(a.shape[1]):
        ok = a[:, j] <= left
        take[:, j] = ok
        left -= a[:, j] * ok
    return torch.from_numpy(take).to(sz.device)


def adaptive_sizes(n_atoms):
    """Split n_atoms into block sizes 1, 2, 4 (about 1/4, 1/4, 1/2 of the atoms)."""
    n4, n2 = (n_atoms // 2) // 4, (n_atoms // 4) // 2
    return [4] * n4 + [2] * n2 + [1] * (n_atoms - 4 * n4 - 2 * n2)


class AdaptiveBSF(LanguageBSF):
    """Orthonormal frames of different sizes under a per-sample budget of k active dimensions."""

    def __init__(self, d, sizes, k, alpha=1.0):
        super().__init__(d, len(sizes), max(sizes))
        self.sizes, self.k, self.alpha = list(sizes), int(k), float(alpha)
        self.B_raw = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.linalg.qr(torch.randn(sum(s == m for s in sizes), d, m))[0])
             for m in sorted(set(sizes), reverse=True)])
        ordered = sorted(sizes, reverse=True)
        self.register_buffer("size_t", torch.tensor(ordered))
        self.register_buffer("owner", torch.repeat_interleave(torch.arange(len(ordered)), torch.tensor(ordered)))
        self.gamma = torch.nn.Parameter(torch.ones(len(ordered)))

    def decoder_atoms(self):
        """Flat [n_atoms, d], blocks ordered from largest to smallest."""
        return torch.cat([orthonormal(B).permute(0, 2, 1).reshape(-1, self.d) for B in self.B_raw])

    def units(self):
        return list(torch.split(self.decoder_atoms().detach(), self.size_t.tolist()))

    def encode(self, x):
        x = x.to(self.b_dec.device, self.b_dec.dtype)
        z = (x - self.b_dec) @ self.decoder_atoms().t() * self.gamma[self.owner]
        n, G = len(x), len(self.size_t)
        energy = torch.zeros(n, G, device=z.device, dtype=z.dtype).index_add(1, self.owner, z ** 2)
        score = energy.detach() / self.size_t.to(z.dtype) ** self.alpha
        order = score.argsort(dim=1, descending=True)
        take = greedy_take(self.size_t[order], self.k)
        mask = torch.zeros(n, G, device=z.device, dtype=z.dtype).scatter_(1, order, take.to(z.dtype))
        return z * mask[:, self.owner]

    def decode(self, z):
        return z @ self.decoder_atoms() + self.b_dec

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def _pca_frames(V, G, d, b, device):
    """G orthonormal b-frames: consecutive principal-component groups first, random for the rest."""
    B = torch.linalg.qr(torch.randn(G, d, b, device=device))[0]
    n = min(G, len(V) // b)
    B[:n] = V[:n * b].reshape(n, b, d).permute(0, 2, 1)
    return B


def build(method, cfg, train, mu, *, n_atoms, b, k, device):
    """method in {sae, global, local, adaptive}; cfg = dict(init, lr[, alpha])."""
    d, init = train.shape[1], cfg["init"]
    V = pca_dirs(train, mu, n_atoms).to(device) if init == "pca" else None
    if method == "sae":
        m = BatchTopKSAE(d, n_atoms, k, device=device)
        with torch.no_grad():
            w = F.normalize(torch.randn(n_atoms, d, device=device), dim=1)
            if V is not None:
                w[:len(V)] = F.normalize(V, dim=1)
            m.decoder.bias.zero_(); m.encoder.bias.zero_()
            m.encoder.weight.copy_(w); m.decoder.weight.copy_(w.T)
        return m
    if method == "adaptive":
        m = AdaptiveBSF(d, adaptive_sizes(n_atoms), k, cfg["alpha"]).to(device)
        with torch.no_grad():
            m.b_dec.copy_(mu.reshape(-1).to(device))
            xc = (train - mu).to(device)
            used = 0
            for P in m.B_raw:
                g, _, s = P.shape
                if V is None:  # data init: each frame from random centred training points
                    A = xc[torch.randint(len(xc), (g, s), device=device)].permute(0, 2, 1)
                    P.copy_(torch.linalg.qr(A + 1e-4 * torch.randn_like(A))[0])
                else:  # PCA init, restarting from the top component for each block size
                    P.copy_(_pca_frames(V, g, d, s, device))
                used += g * s
        return m
    cls = {"global": FastGrassmannianBSF, "local": FastAffineBSF}[method]
    G = n_atoms // b
    m = cls(d, G, b, k // b).to(device)
    with torch.no_grad():
        m.b_dec.copy_(mu.reshape(-1).to(device))
        if V is None:
            m.init_from_data(train)
        else:
            m.B_raw.copy_(_pca_frames(V, G, d, b, device))
        if method == "local":
            m.init_centres(train)
    return m


def fit(method, cfg, S, mu, *, n_atoms, b, k, steps, batch, seed, device):
    """Train one config. Returns (model, reconstruct_fn)."""
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    m = build(method, cfg, S["train"], mu, n_atoms=n_atoms, b=b, k=k, device=device)
    # The SAE sees centred inputs (decoder bias starts at 0); BSFs learn b_dec from the same train mean.
    shift = mu.to(device) if method == "sae" else torch.zeros_like(mu).to(device)
    xtr = S["train"].to(device) - shift
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"], fused=str(device).startswith("cuda"))
    bs = min(batch, len(xtr))
    for _ in range(steps):
        xb = xtr[torch.randint(len(xtr), (bs,), device=device)]
        loss = F.mse_loss(m(xb)[0], xb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if method == "sae":
            with torch.no_grad():
                m.decoder.weight.div_(m.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))
    m.eval()

    @torch.no_grad()
    def recon(x):
        return m(x.to(device) - shift)[0].cpu() + shift.cpu()

    return m, recon


def configs(method):
    if method == "adaptive":
        return {f"init={i},alpha={a}": {"init": i, "alpha": a, "lr": 3e-3} for i in ("data", "pca") for a in (0.5, 1.0)}
    inits = ("random", "pca") if method == "sae" else ("data", "pca")
    return {f"init={i},lr={lr}": {"init": i, "lr": lr} for i in inits for lr in (1e-3, 3e-3)}


def select_and_score(method, S, mu, **kw):
    """4 configs, chosen on VAL FVE; only the chosen one is scored on test."""
    fits = {name: fit(method, cfg, S, mu, **kw) for name, cfg in configs(method).items()}
    val = {name: fve(S["val"], r(S["val"]), mu) for name, (_, r) in fits.items()}
    best = max(val, key=val.get)
    model, recon = fits[best]
    return best, val, model, recon
