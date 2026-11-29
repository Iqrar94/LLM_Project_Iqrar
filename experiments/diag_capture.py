"""Diagnostic (no LLM needed): does each method's support span contain the CONCEPT direction?
Dmu = centred class-mean matrix of the causal task's classes (TRAIN rows). capture(S) = ||P_S Dmu||^2 / ||Dmu||^2,
P_S = projector onto the span of the support's atoms. Supports: refit (reconstruction-selected, as in stage5b), oracle
(greedy on capture with the same budget; = what the dictionary can offer), whole dictionary span, PCA top-k.
Also reports capture of TEST class means by the same supports (selection used train only)."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV
from experiments.stage3_refit import greedy_refit
from experiments.stage5b_causal import sector, split_idx, RES
from experiments.common import OUT

def classes(name):
    c = torch.load(data.CACHE_DIR / f"{name}.pt", map_location="cpu"); X = c["activations"].float()
    cls = np.array([l["day_idx"] for l in c["labels"]]) if name == "days" else np.array([sector(l["hue"]) for l in c["labels"]])
    return X, cls

def cmeans(X, cls, mu, mn=3):
    ms = [X[cls == k].mean(0) - mu for k in range(7) if (cls == k).sum() >= mn]
    if len(ms) < 2: return None
    M = torch.stack(ms); return M - M.mean(0, keepdim=True)

def orth(A):  # rows -> orthonormal rows spanning them
    Q, R = torch.linalg.qr(A.T.double()); keep = R.diagonal().abs() > 1e-8 * R.diagonal().abs().max(); return Q[:, keep].T.float()

def capture(basis, D): 
    if basis is None or len(basis) == 0: return 0.0
    return float(((D @ basis.T) ** 2).sum() / (D ** 2).sum())

def oracle(units, D, n):  # units: list of [m_u,d] atom blocks; greedy on residual capture
    res = D.clone(); chosen = []; basis = []
    for _ in range(n):
        best, bg, bq = None, -1, None
        for u, A in enumerate(units):
            if u in chosen: continue
            Q = orth(A - (A @ torch.cat(basis).T) @ torch.cat(basis)) if basis else orth(A)
            if len(Q) == 0: continue
            g = float(((res @ Q.T) ** 2).sum())
            if g > bg: best, bg, bq = u, g, Q
        chosen.append(best); basis.append(bq); res = res - (res @ bq.T) @ bq
    return chosen

def main():
    s1 = json.loads((RES / "stage1.json").read_text()); s2 = json.loads((RES / "stage2_sae.json").read_text()); out = {}
    for tname in ["days", "colors"]:
        X, cls = classes(tname); _, G, b, l0, _ = CFG[tname]; k = 8 if tname == "days" else 9
        for seed in [42, 7, 123, 0, 1]:
            S = load_splits(tname, seed); mu = S["train"].mean(0, keepdim=True); tr, te = split_idx(len(X), seed)
            bsf = train_bsf_cfg(S, tname, mu, s1[f"{tname}|bsf|{seed}"]["best"], seed); sae = train_sae_cfg(S, tname, mu, s2[f"{tname}|sae|{seed}"]["best"], seed)
            with torch.no_grad():
                atoms = bsf.atoms().detach().cpu(); gam = bsf.gamma.detach().cpu(); bd = bsf.b_dec.detach().cpu(); dec = sae.decoder.weight.detach().cpu()
                Zb = (((S["train"] - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(tr), G, b) * gam[None, :, None])
                Zs = F.relu(sae.encoder((S["train"] - mu).to(DEV))).cpu()
                Rr = (S["train"] - mu).to(DEV)
                rb = greedy_refit(Rr, Zb.to(DEV), k // b); rs = greedy_refit(Rr, Zs.to(DEV)[:, :, None], k)
            D, Dte = cmeans(X[tr], cls[tr], mu[0]), cmeans(X[te], cls[te], mu[0], 1)
            Ub = [atoms[u] for u in range(G)]; Us = [dec[:, u][None] for u in range(dec.shape[1])]
            pcs = torch.linalg.svd((S["train"] - mu).double(), full_matrices=False)[2].float()
            sup = {"pca": orth(pcs[:k]), "bsf_refit": orth(torch.cat([Ub[u] for u in rb])), "sae_refit": orth(torch.cat([Us[u] for u in rs])),
                   "bsf_oracle": orth(torch.cat([Ub[u] for u in oracle(Ub, D, k // b)])), "sae_oracle": orth(torch.cat([Us[u] for u in oracle(Us, D, k)])),
                   "bsf_all": orth(torch.cat(Ub)), "sae_all": orth(torch.cat(Us))}
            r = {n: {"train": capture(B, D), "test": capture(B, Dte) if Dte is not None else None, "dim": len(B)} for n, B in sup.items()}
            out[f"{tname}|{seed}"] = r; print(tname, seed, {n: (round(v["train"], 2), v["dim"]) for n, v in r.items()}, flush=True)
    (OUT / "diag_capture.json").write_text(json.dumps(out, indent=1))
    for t in ["days", "colors"]:
        ks = [x for x in out if x.startswith(t)]; print(t, {n: round(float(np.mean([out[x][n]["train"] for x in ks])), 3) for n in out[ks[0]]})

if __name__ == "__main__": main()
