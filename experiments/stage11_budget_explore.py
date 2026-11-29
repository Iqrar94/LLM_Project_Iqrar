"""Stage 11 (EXPLORATORY): does the BSF - SAE gap depend on the active budget?

Validation FVE only; test rows are removed before any model is fitted. Both methods get the same atoms, active
dimensions, configs and steps, and the recipe frozen for them in Stage 10 screening. The base budget is not rerun
(it is already in stage10_screen.json). A gap found here is a hypothesis, not a result.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG, fve, load_splits
from experiments.stage10_encoders import CONFIGS, METHODS, ROOT, SCREEN_SEEDS, fit, frozen_recipes

BLOCKS = (1, 2, 6)  # active BSF blocks; active dimensions k = blocks x block size for both methods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifolds", nargs="+", default=list(CFG))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--device", default=data.DEVICE)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    screen = json.loads((ROOT / "experiments" / "final_results" / "stage10_screen.json").read_text())
    recipes = frozen_recipes(screen)
    base = dict(CFG)
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for seed in SCREEN_SEEDS:
        for man in a.manifolds:
            S = load_splits(man, seed)
            S = {k: v for k, v in S.items() if not k.startswith("test")}
            mu = S["train"].mean(0, keepdim=True)
            _, G, b, _, label = base[man]
            for l0 in BLOCKS:
                CFG[man] = (l0 * b, G, b, l0, label)
                for meth in METHODS:
                    key = f"{man}|{meth}|{l0}|{seed}"
                    if key in res:
                        continue
                    recipe, t0, val = recipes[f"{man}|{meth}"], time.time(), {}
                    for cfg in CONFIGS:
                        _, recon = fit(meth, man, recipe, cfg, S, mu, seed, a.steps, a.device)
                        val[cfg] = fve(S["val"], recon(S["val"]), mu)
                    res[key] = {"k": l0 * b, "recipe": recipe, "val": val}
                    print(f"{key:28s} val {max(val.values()):.4f} ({time.time() - t0:.0f}s)", flush=True)
                    a.out.write_text(json.dumps(res, indent=1))
            CFG[man] = base[man]


if __name__ == "__main__":
    main()
