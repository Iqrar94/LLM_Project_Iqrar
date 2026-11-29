"""Geometric descriptors of each manifold (CPU only): intrinsic dimension, local PCA, tangent-space principal angles.
Work in the top-50 PCA space of the centred activations. For anchors (up to 200 rows), local PCA on the k nearest rows.
 pr_dim   : participation ratio of the global covariance spectrum
 d90      : global PCs for 90% variance
 loc_d90  : mean local PCs for 90% of local variance (k nearest rows)
 loc_top2 : mean fraction of local variance in the top-2 local directions (b = 2 block)
 angle    : mean largest principal angle (deg) between 2-D tangent spaces of an anchor and its nearest anchor
 glob_gap : global top-2... fraction of local top-2 variance that lies in the global top-8 PCA subspace (low = tangents rotate away from the global span)
"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG
from experiments.common import OUT
RES = Path(__file__).resolve().parent / "final_results"

def analyse(X, k_nn=20, n_anchor=200, seed=0):
    X = X - X.mean(0, keepdims=True); U, s, Vt = np.linalg.svd(X, full_matrices=False); ev = s ** 2; ev = ev / ev.sum()
    P = X @ Vt[:50].T; n = len(P); rng = np.random.default_rng(seed); anc = rng.choice(n, size=min(n_anchor, n), replace=False)
    k = min(k_nn, max(8, n // 10)); tang, ld90, top2, gg = [], [], [], []
    D = ((P[anc][:, None] - P[None]) ** 2).sum(-1)
    for a_i, a in enumerate(anc):
        nb = np.argsort(D[a_i])[:k]; L = P[nb] - P[nb].mean(0); _, ls, lVt = np.linalg.svd(L, full_matrices=False); lv = ls ** 2; lv = lv / lv.sum()
        ld90.append(int(np.searchsorted(np.cumsum(lv), 0.9) + 1)); top2.append(float(lv[:2].sum())); tang.append(lVt[:2])
        gg.append(float((np.linalg.norm(lVt[:2][:, :8], axis=1) ** 2).mean()))
    ang = []
    Pa = P[anc]; Da = ((Pa[:, None] - Pa[None]) ** 2).sum(-1); np.fill_diagonal(Da, np.inf)
    for i in range(len(anc)):
        j = int(np.argmin(Da[i])); sv = np.linalg.svd(tang[i] @ tang[j].T, compute_uv=False); ang.append(float(np.degrees(np.arccos(np.clip(sv.min(), -1, 1)))))
    return {"n": n, "pr_dim": float(1 / (ev ** 2).sum()), "d90": int(np.searchsorted(np.cumsum(ev), 0.9) + 1), "loc_d90": float(np.mean(ld90)),
            "loc_top2": float(np.mean(top2)), "angle_deg": float(np.mean(ang)), "glob_gap": float(np.mean(gg))}

def main():
    out = {}
    for man in CFG:
        c = torch.load(data.CACHE_DIR / f"{man}.pt", map_location="cpu"); X = c["activations"].float().numpy()
        out[man] = analyse(X); print(man, {a: round(b, 3) if isinstance(b, float) else b for a, b in out[man].items()}, flush=True)
    (OUT / "geometry.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__": main()
