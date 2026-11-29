"""Robustness: extend the kernel-PCA and AE grids past the Stage-1 edges (val-selected, test scored once)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import CFG, load_splits
from experiments.stage1_curved import run_kpca, run_ae

ap = argparse.ArgumentParser()
ap.add_argument("--manifolds", nargs="+", default=["years", "days", "geography", "colors"])
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args(); res = {}
for man in a.manifolds:
    k = CFG[man][0]
    for sd in a.seeds:
        S = load_splits(man, sd); mu = S["train"].mean(0, keepdim=True)
        kc = {f"g={g}": run_kpca(S, k, mu, g) for g in (1.0, 2.0, 4.0, 8.0, 16.0)}
        ac = {f"h={h},lr={lr}": run_ae(S, k, mu, h, lr, sd) for h in (1024, 2048, 4096) for lr in (1e-3, 3e-3)}
        for name, cfgs in (("kpca", kc), ("ae", ac)):
            best = max(cfgs, key=lambda n: cfgs[n]["val"])
            res[f"{man}|{name}|{sd}"] = {"best": best, "test": cfgs[best]["test"], "val": cfgs[best]["val"], "all": cfgs}
            print(f"{man:10s} {name:4s} seed={sd:3d} best[{best}] val {cfgs[best]['val']:.4f} TEST {cfgs[best]['test']:.4f}", flush=True)
        a.out.write_text(json.dumps(res, indent=1))
