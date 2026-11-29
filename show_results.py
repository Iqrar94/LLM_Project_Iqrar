"""Print the main result tables from the saved JSON files (no training, a few seconds).

    python show_results.py
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).parent / "experiments" / "final_results"
SEEDS = [0, 1, 7, 42, 123]
SETS = ["years", "days", "colors", "geography", "age", "formality", "sent_length", "temperature"]


def load(name):
    return json.loads((RES / name).read_text())


def verdict(diff):
    """Win/loss only if the mean gap is above 2 std and has the same sign in every seed."""
    diff = np.asarray(diff)
    if abs(diff.mean()) > 2 * diff.std(ddof=1) and (np.all(diff > 0) or np.all(diff < 0)):
        return "win" if diff.mean() > 0 else "loss"
    return "tie"


def reconstruction():
    s1, s2 = load("stage1.json"), load("stage2_sae.json")
    print("Test FVE, mean of 5 seeds")
    print(f"{'set':13s}{'PCA':>7s}{'kPCA':>7s}{'AE':>7s}{'SAE':>7s}{'BSF':>7s}{'BSF-SAE':>10s}  verdict")
    for m in SETS:
        v = {k: np.array([s1[f"{m}|{k}|{s}"]["test"] for s in SEEDS]) for k in ("pca", "kpca", "ae", "bsf")}
        sae = np.array([s2[f"{m}|sae|{s}"]["test"] for s in SEEDS])
        d = v["bsf"] - sae
        print(f"{m:13s}{v['pca'].mean():7.3f}{v['kpca'].mean():7.3f}{v['ae'].mean():7.3f}{sae.mean():7.3f}"
              f"{v['bsf'].mean():7.3f}{d.mean():+10.3f}  {verdict(d)}")


def causal():
    print("\nPatching and steering, BSF against SAE (16 comparisons)")
    totals = {kind: {"win": 0, "tie": 0, "loss": 0} for kind in ("code", "proj")}
    for fname, field, title in (("stage12_projection.json", "patch", "patching"),
                                ("stage13_steer_projection.json", "hit", "steering")):
        d = load(fname)
        print(f"\n{title}")
        print(f"{'model':6s}{'task':8s}{'units':8s}{'edit':6s}{'PCA':>7s}{'SAE':>7s}{'BSF':>7s}  verdict")
        for task in ("days", "colors"):
            for var in ("orig", "v2"):
                for units in ("refit", "causal"):
                    for kind in ("code", "proj"):
                        get = lambda m, e: np.array(
                            [d[f"{var}|{task}|{s}"][field][f"{m}_{units}|{e}"] for s in SEEDS])
                        bsf, sae, pca = get("bsf", kind), get("sae", kind), get("pca", "proj")
                        v = verdict(bsf - sae)
                        totals[kind][v] += 1
                        print(f"{var:6s}{task:8s}{units:8s}{kind:6s}{pca.mean():7.3f}{sae.mean():7.3f}"
                              f"{bsf.mean():7.3f}  {v}")
    print()
    for kind, label in (("code", "code edit"), ("proj", "projection edit")):
        t = totals[kind]
        print(f"{label:16s}: {t['win']} wins / {t['tie']} ties / {t['loss']} losses for BSF")


if __name__ == "__main__":
    reconstruction()
    causal()
    print("\norig = base models, v2 = PCA-initialised models; refit/causal = how the units were chosen.")
