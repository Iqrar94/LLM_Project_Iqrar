"""Stage 3b: fixed-support compactness under a REFIT selection rule (artefact check).

Units are chosen greedily on TRAIN by least-squares fit (intercept + all chosen units' codes -> x - mean),
and the held-out score uses the refit coefficients. Same rule for BSF blocks and SAE features.
Code kinds: 'on' = always-on projections (BSF: gamma*D^T(x-b); SAE: relu(encoder)) and 'own' = the model's sparse codes.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG, fve, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV, CACHE


def greedy_refit(R, Z, n_units):
    """R [N,d] targets; Z [N,U,b] codes. Forward selection by train SSE under LS with intercept."""
    N, U, b = Z.shape
    Q = torch.ones(N, 1, device=R.device) / N ** 0.5
    Rres = R - Q @ (Q.T @ R)
    chosen = []
    for _ in range(n_units):
        best_u, best_gain, best_Qu = None, -1.0, None
        for u in range(U):
            if u in chosen: continue
            C = Z[:, u] - Q @ (Q.T @ Z[:, u])
            Qu, Rr = torch.linalg.qr(C)
            keep = Rr.diagonal().abs() > 1e-6 * max(Rr.diagonal().abs().max().item(), 1e-12)
            Qu = Qu[:, keep]
            if Qu.shape[1] == 0: continue
            gain = ((Qu.T @ Rres) ** 2).sum().item()
            if gain > best_gain: best_u, best_gain, best_Qu = u, gain, Qu
        if best_u is None: break
        chosen.append(best_u); Q = torch.cat([Q, best_Qu], 1); Rres = R - Q @ (Q.T @ R)
    return chosen


def refit_fve(Ztr, Zte, Rtr, units, Xte, mu):
    ones = lambda n: torch.ones(n, 1, device=Ztr.device)
    A = torch.cat([ones(len(Ztr)), Ztr[:, units].reshape(len(Ztr), -1)], 1)
    B = torch.cat([ones(len(Zte)), Zte[:, units].reshape(len(Zte), -1)], 1)
    W = torch.linalg.pinv(A) @ Rtr
    return fve(Xte, (B @ W).cpu() + mu, mu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifolds", nargs="+", default=["colors", "age"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    s1 = json.loads((CACHE.parent / "experiments" / "final_results" / "stage1.json").read_text()); s2 = json.loads((CACHE.parent / "experiments" / "final_results" / "stage2_sae.json").read_text())
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for man in a.manifolds:
        k, G, b, l0, _ = CFG[man]
        budgets = [b * j for j in range(1, 4 * k // b + 1)]
        for sd in a.seeds:
            key = f"{man}|{sd}"
            if key in res: continue
            S = load_splits(man, sd); mu = S["train"].mean(0, keepdim=True)
            Rtr = (S["train"] - mu).to(DEV)
            out = {}
            m = train_bsf_cfg(S, man, mu, s1[f"{man}|bsf|{sd}"]["best"], sd)
            with torch.no_grad():
                atoms = m.atoms().to(DEV); bd = m.b_dec
                xtr, xte = S["train"].to(DEV), S["test"].to(DEV)
                full = lambda xx: (((xx - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(xx), G, b)) * m.gamma[None, :, None]
                kinds = {"on": (full(xtr), full(xte)), "own": (m(xtr)[1], m(xte)[1])}
            for kind, (Ztr, Zte) in kinds.items():
                order = greedy_refit(Rtr, Ztr, max(budgets) // b)
                out[f"bsf_{kind}"] = {n: refit_fve(Ztr, Zte, Rtr, order[:n // b], S["test"], mu) for n in budgets if n // b <= len(order)}
            sae = train_sae_cfg(S, man, mu, s2[f"{man}|sae|{sd}"]["best"], sd)
            with torch.no_grad():
                c = lambda x: (x - mu).to(DEV)
                kinds = {"on": (F.relu(sae.encoder(c(S["train"]))), F.relu(sae.encoder(c(S["test"])))),
                         "own": (sae.encode(c(S["train"])), sae.encode(c(S["test"])))}
            for kind, (Ztr, Zte) in kinds.items():
                Z3, Zt3 = Ztr[:, :, None], Zte[:, :, None]
                order = greedy_refit(Rtr, Z3, max(budgets))
                out[f"sae_{kind}"] = {n: refit_fve(Z3, Zt3, Rtr, order[:n], S["test"], mu) for n in budgets if n <= len(order)}
            P = PCA(n_components=min(4 * k, len(S["train"]) - 1)).fit((S["train"] - mu).numpy()); C = torch.from_numpy(P.components_).float()
            out["pca"] = {n: fve(S["test"], (S["test"] - mu) @ C[:n].T @ C[:n] + mu, mu) for n in budgets if n <= len(C)}
            res[key] = out; a.out.write_text(json.dumps(res, indent=1))
            kk = str(b * round(k / b)); ks = str(k)
            print(f"{man:8s} s={sd:3d} @k={k}: BSF on {out['bsf_on'].get(int(kk),float('nan')):.3f} own {out['bsf_own'].get(int(kk),float('nan')):.3f} | "
                  f"SAE on {out['sae_on'].get(int(ks),float('nan')):.3f} own {out['sae_own'].get(int(ks),float('nan')):.3f} | PCA {out['pca'].get(int(ks),float('nan')):.3f}", flush=True)


if __name__ == "__main__":
    main()
