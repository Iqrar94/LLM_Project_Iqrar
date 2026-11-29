"""Stage 1: BSF vs linear PCA vs kernel PCA vs dense non-linear AE, equal k and equal tuning.

Each method: <=4 configs, selected on VAL FVE, selected model scored once on TEST.
"""
import argparse, contextlib, io, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA, KernelPCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from concept_manifolds.bsf import GrassmannianBSF, train_bsf
from experiments.common import CFG, fve, readout_r2, load_splits

DEV = data.DEVICE


def _ret(fve_val, fve_test, fve_train, r2, extra=None):
    return {"val": fve_val, "test": fve_test, "train": fve_train, "r2": r2, **(extra or {})}


# ---------------- methods: each returns dict(val,test,train,r2) for one config ----------------
def run_pca(S, k, mu):
    P = PCA(n_components=min(k, len(S["train"]) - 1)).fit((S["train"] - mu).numpy())
    C = torch.from_numpy(P.components_).float()
    enc = lambda x: (x - mu) @ C.T
    dec = lambda z: z @ C + mu
    f = lambda x: fve(x, dec(enc(x)), mu)
    return _ret(f(S["val"]), f(S["test"]), f(S["train"]),
                readout_r2(S["train_y"], S["test_y"], enc(S["train"]).numpy(), enc(S["test"]).numpy()))


def run_kpca(S, k, mu, g):
    s = ((S["train"] - mu) ** 2).sum(1).mean().sqrt().item()  # scalar scale: RBF gamma ~ 1/typical sq. norm
    gam = g / (2 * s * s)
    sc = lambda x: ((x - mu) / s).numpy()
    kp = KernelPCA(n_components=k, kernel="rbf", gamma=gam * s * s, fit_inverse_transform=True, alpha=1e-2,
                   remove_zero_eig=False).fit(sc(S["train"]))
    enc = lambda x: kp.transform(sc(x))
    dec = lambda x: torch.from_numpy(kp.inverse_transform(enc(x))).float() * s + mu
    f = lambda x: fve(x, dec(x), mu)
    return _ret(f(S["val"]), f(S["test"]), f(S["train"]),
                readout_r2(S["train_y"], S["test_y"], enc(S["train"]), enc(S["test"])))


class DenseAE(nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def run_ae(S, k, mu, h, lr, seed, epochs=250):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    s = ((S["train"] - mu) ** 2).sum(1).mean().sqrt().item()
    prep = lambda x: ((x - mu) / s).to(DEV)
    xtr = prep(S["train"])
    m = DenseAE(xtr.shape[1], h, k).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), device=DEV)
        for i in range(0, len(xtr), 32):
            b = xtr[perm[i:i + 32]]
            loss = F.mse_loss(m(b)[0], b); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        dec = lambda x: (m(prep(x))[0].cpu() * s + mu)
        enc = lambda x: m(prep(x))[1].cpu()
        f = lambda x: fve(x, dec(x), mu)
        return _ret(f(S["val"]), f(S["test"]), f(S["train"]),
                    readout_r2(S["train_y"], S["test_y"], enc(S["train"]).numpy(), enc(S["test"]).numpy()))


def run_bsf(S, man, mu, init, lr, seed, epochs=250):
    _, G, b, l0, _ = CFG[man]
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    m = GrassmannianBSF(data.D_MODEL, G, b, l0).to(DEV)
    m.b_dec.data.copy_(mu.reshape(-1).to(DEV))
    if init == "data":
        m.init_from_data(S["train"])
    elif init == "pca":
        from experiments.common import pca_dirs
        V = pca_dirs(S["train"], mu, G * b).to(DEV); B = torch.linalg.qr(torch.randn(G, data.D_MODEL, b, device=DEV))[0]
        n_full = len(V) // b; B[:n_full] = V[:n_full * b].reshape(n_full, b, -1).permute(0, 2, 1); m.B_raw.data.copy_(B)
    with contextlib.redirect_stdout(io.StringIO()):
        train_bsf(m, S["train"], epochs=epochs, batch_size=min(32, len(S["train"])), lr=lr, snr=0.0,
                  device=DEV, log_every=epochs, init_bias=True)
    m.eval()
    with torch.no_grad():
        f = lambda x: fve(x, m(x.to(DEV))[0].cpu(), mu)
        z = lambda x: m(x.to(DEV))[1].reshape(len(x), -1).cpu().numpy()
        return _ret(f(S["val"]), f(S["test"]), f(S["train"]),
                    readout_r2(S["train_y"], S["test_y"], z(S["train"]), z(S["test"])))


def grid(method, man, seed):
    if method == "pca": return {"-": lambda S, k, mu: run_pca(S, k, mu)}
    if method == "kpca":
        return {f"g={g}": (lambda S, k, mu, g=g: run_kpca(S, k, mu, g)) for g in (0.25, 0.5, 1.0, 2.0)}
    if method == "ae":
        return {f"h={h},lr={lr}": (lambda S, k, mu, h=h, lr=lr: run_ae(S, k, mu, h, lr, seed))
                for h in (256, 1024) for lr in (1e-3, 3e-4)}
    if method == "bsf":
        return {f"init={i},lr={lr}": (lambda S, k, mu, i=i, lr=lr: run_bsf(S, man, mu, i, lr, seed))
                for i in ("random", "data") for lr in (1e-3, 3e-3)}
    if method == "bsf2":
        return {f"init={i},lr={lr}": (lambda S, k, mu, i=i, lr=lr: run_bsf(S, man, mu, i, lr, seed))
                for i in ("data", "pca") for lr in (1e-3, 3e-3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifolds", nargs="+", default=list(CFG))
    ap.add_argument("--methods", nargs="+", default=["pca", "kpca", "ae", "bsf"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for man in a.manifolds:
        k = CFG[man][0]
        for sd in a.seeds:
            S = load_splits(man, sd)
            mu = S["train"].mean(0, keepdim=True)
            for meth in a.methods:
                key = f"{man}|{meth}|{sd}"
                if key in res: continue
                t0 = time.time(); cfgs = {}
                for name, fn in grid(meth, man, sd).items():
                    cfgs[name] = fn(S, k, mu)
                best = max(cfgs, key=lambda n: cfgs[n]["val"])
                res[key] = {"best": best, "test": cfgs[best]["test"], "val": cfgs[best]["val"],
                            "train": cfgs[best]["train"], "r2": cfgs[best]["r2"], "all": cfgs}
                print(f"{man:12s} {meth:5s} seed={sd:3d} best[{best}] val {cfgs[best]['val']:.4f} "
                      f"TEST {cfgs[best]['test']:.4f} r2 {cfgs[best]['r2']:.3f} ({time.time()-t0:.0f}s)", flush=True)
                a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
