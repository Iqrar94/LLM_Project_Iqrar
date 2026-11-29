"""Stage 3c: equal-ATOM-budget capture for the dense AE and kernel PCA (no unit-wise support exists for them).

Definition: at budget m (m = b, 2b, ... up to k) retrain the AE with an m-dim bottleneck and fit kPCA with m
components, using the Stage-1 val-selected hyper-parameters for that manifold/seed (NOT re-tuned per m).
Compared with PCA@m and with BSF / SAE refit-selected supports at m atoms (from stage3_refit.json).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import CFG, load_splits
from experiments.stage1_curved import run_pca, run_kpca, run_ae
from experiments.common import OUT

RES = Path(__file__).resolve().parent / "final_results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifolds", nargs="+", default=["years", "days", "colors", "geography", "age"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--out", type=Path, default=OUT / "stage3c_dense.json")
    a = ap.parse_args()
    s1 = json.loads((RES / "stage1.json").read_text()); rf = json.loads((RES / "stage3_refit.json").read_text())
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for man in a.manifolds:
        k, G, b, l0, _ = CFG[man]
        budgets = [b * j for j in range(1, max(1, round(k / b)) + 1)]
        for sd in a.seeds:
            key = f"{man}|{sd}"
            if key in res: continue
            S = load_splits(man, sd); mu = S["train"].mean(0, keepdim=True); out = {}
            g = float(s1[f"{man}|kpca|{sd}"]["best"].split("g=")[1])
            cfg = s1[f"{man}|ae|{sd}"]["best"]; h = int(cfg.split("h=")[1].split(",")[0]); lr = float(cfg.split("lr=")[1])
            for m in budgets:
                out[str(m)] = {"pca": run_pca(S, m, mu)["test"], "kpca": run_kpca(S, m, mu, g)["test"],
                               "ae": run_ae(S, m, mu, h, lr, sd)["test"],
                               "bsf_refit": rf[key]["bsf_on"].get(str(m)), "sae_refit": rf[key]["sae_on"].get(str(m))}
            res[key] = out; a.out.write_text(json.dumps(res, indent=1))
            print(man, sd, {m: {n: round(v, 3) for n, v in d.items() if v is not None} for m, d in out.items()}, flush=True)


main()
