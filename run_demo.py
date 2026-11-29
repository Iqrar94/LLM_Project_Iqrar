"""Small live experiment: PCA vs BSF vs TopK SAE on the Days and Years activations.

Uses the cached Llama activations in cache/, so no model download is needed.
Runs on CPU (or GPU if available), one seed, same configs as stages 1 and 2.

    python run_demo.py
    python run_demo.py --manifolds days age --seed 7
"""
import argparse
import json
import time
from pathlib import Path

from experiments.common import CFG, load_splits
from experiments.stage1_curved import grid, run_pca
from experiments.stage2_sae import run_sae

SMALL = ["days", "years", "age", "temperature"]  # activation files shipped with the code
SAVED = Path(__file__).parent / "experiments" / "final_results"


def best_on_val(results):
    return max(results, key=lambda r: r["val"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifolds", nargs="+", default=["days", "years"], choices=SMALL)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    stage1 = json.loads((SAVED / "stage1.json").read_text())
    stage2 = json.loads((SAVED / "stage2_sae.json").read_text())

    for man in args.manifolds:
        t0 = time.time()
        k, groups, block, _, _ = CFG[man]
        S = load_splits(man, args.seed)
        mu = S["train"].mean(0, keepdim=True)
        print(f"\n{man}: {len(S['train'])} train / {len(S['val'])} val / {len(S['test'])} test, "
              f"{k} active dimensions")

        pca = run_pca(S, k, mu)
        print("  training BSF (4 configs) ...", flush=True)
        bsf = best_on_val([fn(S, k, mu) for fn in grid("bsf", man, args.seed).values()])
        print("  training SAE (4 configs) ...", flush=True)
        width = max(16, groups * block)
        sae = best_on_val([run_sae(S, k, mu, width, lr, steps, args.seed)
                           for lr in (5e-4, 2e-3) for steps in (1200, 4000)])

        saved = {"PCA": stage1.get(f"{man}|pca|{args.seed}"),
                 "BSF": stage1.get(f"{man}|bsf|{args.seed}"),
                 "SAE": stage2.get(f"{man}|sae|{args.seed}")}
        print(f"  {'method':8s}{'test FVE':>10s}{'saved':>10s}{'readout R2':>12s}")
        for name, r in (("PCA", pca), ("BSF", bsf), ("SAE", sae)):
            ref = f"{saved[name]['test']:.3f}" if saved[name] else "-"
            print(f"  {name:8s}{r['test']:10.3f}{ref:>10s}{r['r2']:12.3f}")
        print(f"  done in {time.time() - t0:.0f} s")

    print("\n'saved' is the value from the full run (GPU). Small differences on CPU are normal.")


if __name__ == "__main__":
    main()
