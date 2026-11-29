"""Stage 8: global, local and adaptive BSF on the real manifolds, equal steps with SAE-v2 (see EXPERIMENT_PROTOCOL.md)."""
import argparse, json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG, fve, readout_r2, load_splits
from experiments.bsf_variants import select_and_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifolds", nargs="+", default=list(CFG))
    ap.add_argument("--methods", nargs="+", default=["global", "local", "adaptive"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 0, 1])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--device", default=data.DEVICE)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for seed in a.seeds:
        for man in a.manifolds:
            k, G, b, _, _ = CFG[man]
            S = load_splits(man, seed); mu = S["train"].mean(0, keepdim=True)
            for meth in a.methods:
                key = f"{man}|{meth}|{seed}"
                if key in res:
                    continue
                t0 = time.time()
                best, val, model, recon = select_and_score(
                    meth, S, mu, n_atoms=max(16, G * b), b=b, k=k, steps=a.steps, batch=32,
                    seed=seed, device=a.device)
                with torch.no_grad():
                    z = lambda x: model(x.to(a.device))[1].reshape(len(x), -1).cpu().numpy()
                    r2 = readout_r2(S["train_y"], S["test_y"], z(S["train"]), z(S["test"]))
                res[key] = {"best": best, "val": val, "test": fve(S["test"], recon(S["test"]), mu),
                            "train": fve(S["train"], recon(S["train"]), mu), "r2": r2}
                print(f"{key:28s} best[{best}] TEST {res[key]['test']:.4f} ({time.time() - t0:.0f}s)", flush=True)
                a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
