"""Stage 7: planted manifolds with controlled shape, curvature, noise and superposition (see EXPERIMENT_PROTOCOL.md)."""
import argparse, json, math, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import fve, pca_dirs
from experiments.bsf_variants import select_and_score

D = 128
SHAPES = {"disk": 2, "circle": 2, "sphere": 3, "torus": 4, "curve0.5": 8, "curve1.0": 8}  # linear dims
NOISE = (0.01, 0.1)
REGIMES = {"single": (1, 1, 4), "super": (16, 2, 8)}  # (manifolds, active per sample, k)
N_ATOMS, B = 64, 2


def sample_shape(shape, n, g):
    """n points in the shape's own coordinates, centred, mean squared norm 1 in expectation."""
    u = lambda: torch.rand(n, generator=g) * 2 * math.pi
    if shape == "disk":
        r, t = torch.rand(n, generator=g).sqrt(), u()
        x = torch.stack([r * t.cos(), r * t.sin()], 1) * math.sqrt(2.0)
    elif shape == "circle":
        t = u(); x = torch.stack([t.cos(), t.sin()], 1)
    elif shape == "sphere":
        x = torch.randn(n, 3, generator=g); x = x / x.norm(dim=1, keepdim=True)
    elif shape == "torus":
        t, p = u(), u(); x = torch.stack([t.cos(), t.sin(), p.cos(), p.sin()], 1) / math.sqrt(2.0)
    else:
        a, t = float(shape[len("curve"):]), u()
        amp = torch.tensor([a ** h for h in range(4)])
        x = torch.cat([amp[h] * torch.stack([((h + 1) * t).cos(), ((h + 1) * t).sin()], 1) for h in range(4)], 1)
        x = x / (amp ** 2).sum().sqrt()
    return x


def make_data(shape, noise, regime, seed, sizes=(4000, 500, 1000)):
    M, s, _ = REGIMES[regime]
    g = torch.Generator().manual_seed(seed * 100003 + 17)
    m = SHAPES[shape]
    frames = [torch.linalg.qr(torch.randn(D, m, generator=g))[0].T for _ in range(M)]  # [m, D]
    n = sum(sizes)
    clean = torch.zeros(n, D)
    active = torch.rand(n, M, generator=g).argsort(1)[:, :s]  # s distinct manifolds per sample
    for j in range(M):
        rows = (active == j).any(1).nonzero().flatten()
        clean[rows] += sample_shape(shape, len(rows), g) @ frames[j]
    x = clean + torch.randn(n, D, generator=g) * math.sqrt(noise / D)
    cut = [0, sizes[0], sizes[0] + sizes[1], n]
    names = ("train", "val", "test")
    S = {k: x[cut[i]:cut[i + 1]] for i, k in enumerate(names)}
    C = {k: clean[cut[i]:cut[i + 1]] for i, k in enumerate(names)}
    return S, C, frames


def unit_list(method, model):
    with torch.no_grad():
        if method == "sae":
            return [a[None] for a in model.decoder.weight.T.cpu()]
        if method == "adaptive":
            return [u.cpu() for u in model.units()]
        return list(model.atoms().cpu())


def recovery(units, frames):
    """Mean over planted subspaces of the best captured share using <= dim atoms (rounded up to whole blocks)."""
    out = []
    for U in frames:
        budget, res, basis, used = len(U), U.double().clone(), torch.zeros(0, U.shape[1]).double(), set()
        size = max(len(a) for a in units)
        left = math.ceil(budget / size) * size if len({len(a) for a in units}) == 1 else budget
        while left > 0:
            best, gain, bq = None, 0.0, None
            for i, A in enumerate(units):
                if i in used or len(A) > left:
                    continue
                A = A.double(); A = A - (A @ basis.T) @ basis
                _, s, Vt = torch.linalg.svd(A, full_matrices=False)
                Q = Vt[s > 1e-6]
                g = float(((res @ Q.T) ** 2).sum()) / len(units[i])  # gain per atom spent
                if g > gain:
                    best, gain, bq = i, g, Q
            if best is None:
                break
            used.add(best); left -= len(units[best]); basis = torch.cat([basis, bq]); res = res - (res @ bq.T) @ bq
        out.append(1.0 - float((res ** 2).sum()) / budget)
    return sum(out) / len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES))
    ap.add_argument("--noise", type=float, nargs="+", default=list(NOISE))
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES))
    ap.add_argument("--methods", nargs="+", default=["pca", "sae", "global", "local", "adaptive"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 0, 1])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for seed in a.seeds:  # seeds outermost so partial runs cover every condition
        for regime in a.regimes:
            for noise in a.noise:
                for shape in a.shapes:
                    S, C, frames = make_data(shape, noise, regime, seed)
                    mu = S["train"].mean(0, keepdim=True)
                    k = REGIMES[regime][2]
                    for meth in a.methods:
                        key = f"{regime}|{shape}|{noise}|{meth}|{seed}"
                        if key in res:
                            continue
                        t0 = time.time()
                        if meth == "pca":
                            V = pca_dirs(S["train"], mu, k)
                            recon = lambda x: (x - mu) @ V.T @ V + mu
                            best, val, units = "-", {}, [v[None] for v in V]
                        else:
                            best, val, model, recon = select_and_score(
                                meth, S, mu, n_atoms=N_ATOMS, b=B, k=k, steps=a.steps, batch=128,
                                seed=seed, device=a.device)
                            units = unit_list(meth, model)
                        xhat = recon(S["test"])
                        res[key] = {"best": best, "val": val, "test": fve(S["test"], xhat, mu),
                                    "clean": fve(C["test"], xhat, mu), "recovery": recovery(units, frames)}
                        r = res[key]
                        print(f"{key:36s} test {r['test']:.4f} clean {r['clean']:.4f} rec {r['recovery']:.3f} "
                              f"[{best}] ({time.time() - t0:.0f}s)", flush=True)
                        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
