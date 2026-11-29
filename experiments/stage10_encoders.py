"""Stage 10: symmetric encoder comparison, BSF vs SAE (see EXPERIMENT_PROTOCOL.md, Stage 10).

screen  : validation FVE only (test rows are never scored); picks nothing by itself.
confirm : frozen recipe per method and manifold (from the screening outputs), new split seeds, test scored once.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG, fve, load_splits, pca_dirs
from experiments.bsf_variants import orthonormal

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("sae", "bsf")
RECIPES = ("tied-topk", "untied-topk", "tied-pursuit", "untied-pursuit")
CONFIGS = {f"init={i},lr={lr}": (i, lr) for i in ("data", "pca") for lr in (1e-3, 3e-3)}
SCREEN_SEEDS, CONFIRM_SEEDS = (42, 7, 123), (11, 23, 57, 101, 202)


def shape_of(method, man):
    """(units, block size, active units, non-negative). Same atoms and active dimensions for both methods."""
    k, G, b, l0, _ = CFG[man]
    atoms = max(16, G * b)
    return (atoms, 1, k, True) if method == "sae" else (atoms // b, b, l0, False)


class BlockDict(nn.Module):
    def __init__(self, d, G, b, l0, nonneg, tied, pursuit):
        super().__init__()
        self.G, self.b, self.l0, self.nonneg, self.tied, self.pursuit = G, b, l0, nonneg, tied, pursuit
        self.B_raw = nn.Parameter(orthonormal(torch.randn(G, d, b)))
        self.b_dec = nn.Parameter(torch.zeros(d))
        if tied:
            self.gamma = nn.Parameter(torch.ones(G))
        else:
            self.W_enc = nn.Parameter(torch.zeros(d, G * b))
            self.b_enc = nn.Parameter(torch.zeros(G * b))

    def atoms(self):
        return orthonormal(self.B_raw).permute(0, 2, 1).reshape(self.G * self.b, -1)

    def proj(self, r, D):
        if self.tied:
            p = (r @ D.t()).reshape(-1, self.G, self.b) * self.gamma[None, :, None]
        else:
            p = (r @ self.W_enc + self.b_enc).reshape(-1, self.G, self.b)
        return F.relu(p) if self.nonneg else p

    def encode(self, x, D=None):
        D = self.atoms() if D is None else D
        r = x - self.b_dec
        if not self.pursuit:
            p = self.proj(r, D)
            idx = p.norm(dim=-1).topk(self.l0, dim=-1).indices
            return p * torch.zeros(p.shape[:2], device=p.device).scatter_(1, idx, 1.0)[:, :, None]
        z, used = 0, torch.zeros(len(x), self.G, dtype=torch.bool, device=x.device)
        for _ in range(self.l0):
            p = self.proj(r, D)
            score = p.detach().norm(dim=-1).masked_fill(used, -1.0)
            pick = F.one_hot(score.argmax(1), self.G).to(p.dtype)
            used = used | pick.bool()
            zt = p * pick[:, :, None]
            z = z + zt
            r = r - zt.reshape(len(x), -1) @ D
        return z

    def forward(self, x):
        D = self.atoms()
        z = self.encode(x, D)
        return z.reshape(len(x), -1) @ D + self.b_dec, z


def fit(method, man, recipe, cfg, S, mu, seed, steps, device, batch=32):
    G, b, l0, nonneg = shape_of(method, man)
    tied, pursuit = recipe.split("-")[0] == "tied", recipe.split("-")[1] == "pursuit"
    init, lr = CONFIGS[cfg]
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    m = BlockDict(S["train"].shape[1], G, b, l0, nonneg, tied, pursuit).to(device)
    xtr = S["train"].to(device)
    with torch.no_grad():
        m.b_dec.copy_(mu.reshape(-1).to(device))
        xc = xtr - m.b_dec
        if init == "data":
            A = xc[torch.randint(len(xc), (G, b), device=device)].permute(0, 2, 1)
            m.B_raw.copy_(orthonormal(A + 1e-4 * torch.randn_like(A)))
        else:  # principal-component groups first, random frames for the rest
            V = pca_dirs(S["train"], mu, G * b).to(device)
            n = min(G, len(V) // b)
            m.B_raw[:n] = V[:n * b].reshape(n, b, -1).permute(0, 2, 1)
        if not tied:
            m.W_enc.copy_(m.atoms().t())
    opt = torch.optim.Adam(m.parameters(), lr=lr, fused=str(device).startswith("cuda"))
    bs = min(batch, len(xtr))
    for _ in range(steps):
        xb = xtr[torch.randint(len(xtr), (bs,), device=device)]
        loss = F.mse_loss(m(xb)[0], xb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    @torch.no_grad()
    def recon(x):
        return m(x.to(device))[0].cpu()

    return m, recon


def load_dir(d):
    out = {}
    for f in sorted(Path(d).glob("*.json")):
        out.update(json.loads(f.read_text()))
    return out


def frozen_recipes(screen):
    """Per (method, manifold): recipe with the highest mean over screening seeds of the best-config val FVE."""
    best = {}
    for man in CFG:
        for meth in METHODS:
            score = {}
            for r in RECIPES:
                v = [max(screen[f"{man}|{meth}|{r}|{s}"].values()) for s in SCREEN_SEEDS
                     if f"{man}|{meth}|{r}|{s}" in screen]
                if len(v) != len(SCREEN_SEEDS):
                    raise SystemExit(f"screening incomplete: {man} {meth} {r} ({len(v)} seeds)")
                score[r] = float(np.mean(v))
            best[f"{man}|{meth}"] = max(score, key=score.get)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["screen", "confirm"])
    ap.add_argument("--manifolds", nargs="+", default=list(CFG))
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--screen-dir", default=str(ROOT / "cache" / "stage10" / "screen"))
    ap.add_argument("--device", default=data.DEVICE)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    screen = a.phase == "screen"
    seeds = a.seeds or list(SCREEN_SEEDS if screen else CONFIRM_SEEDS)
    steps = a.steps or (2000 if screen else 4000)
    recipes = None if screen else frozen_recipes(load_dir(a.screen_dir))
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for seed in seeds:
        for man in a.manifolds:
            S = load_splits(man, seed); mu = S["train"].mean(0, keepdim=True)
            if screen:
                S = {k: v for k, v in S.items() if not k.startswith("test")}  # test rows are never available here
            jobs = [(m, r) for r in RECIPES for m in METHODS] if screen else \
                   [(m, recipes[f"{man}|{m}"]) for m in METHODS]
            for meth, recipe in jobs:
                key = f"{man}|{meth}|{recipe}|{seed}" if screen else f"{man}|{meth}|{seed}"
                if key in res:
                    continue
                t0 = time.time(); val, fns = {}, {}
                for cfg in CONFIGS:
                    _, fns[cfg] = fit(meth, man, recipe, cfg, S, mu, seed, steps, a.device)
                    val[cfg] = fve(S["val"], fns[cfg](S["val"]), mu)
                best = max(val, key=val.get)
                if screen:
                    res[key] = val
                    msg = f"val {val[best]:.4f}"
                else:
                    res[key] = {"recipe": recipe, "best": best, "val": val[best],
                                "test": fve(S["test"], fns[best](S["test"]), mu)}
                    msg = f"{recipe:15s} TEST {res[key]['test']:.4f}"
                print(f"{key:40s} {msg} [{best}] ({time.time() - t0:.0f}s)", flush=True)
                a.out.write_text(json.dumps(res, indent=1))
            if not screen and f"{man}|saev2|{seed}" not in res:  # secondary comparator, unchanged procedure
                from experiments.stage2_sae import run_sae
                k, G, b, _, _ = CFG[man]
                runs = [run_sae(S, k, mu, max(16, G * b), lr, 4000, seed, init)
                        for init in ("random", "pca") for lr in (5e-4, 2e-3)]
                r = max(runs, key=lambda x: x["val"])
                res[f"{man}|saev2|{seed}"] = {"val": r["val"], "test": r["test"]}
                print(f"{man}|saev2|{seed} TEST {r['test']:.4f}", flush=True)
                a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
