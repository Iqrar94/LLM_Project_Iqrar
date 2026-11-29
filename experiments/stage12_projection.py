"""Stage 12 control: is the causal gap a property of the selected SUPPORT or of the code-based EDIT?

Stage 5b patches a support by writing codes: for BSF and PCA (orthonormal atoms) this equals the orthogonal projection of
(clean - corrupt) onto the support, but for the SAE it goes through the encoder and is not a projection. Here every
support saved by Stage 5b is patched twice on the same prompt pairs:
  code : the Stage 5b edit (reproduction check against the stored value)
  proj : P_S (x_clean - x_corrupt), P_S = orthogonal projector onto the span of the support's decoder atoms
No new selection is done: supports are read from the Stage 5b result files. Eval prompts and pairs replicate Stage 5b by
consuming the same random stream.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV
from experiments.stage3_refit import greedy_refit
from experiments.stage5_steering import load_model
from experiments.stage5b_causal import Runner, Task, split_idx, NPC, RES
from experiments.common import OUT


def span_proj(atoms, v):
    """Orthogonal projection of v [d] onto the row span of atoms [m,d]."""
    Q, R = torch.linalg.qr(atoms.double().T)
    Q = Q[:, R.diagonal().abs() > 1e-8 * R.diagonal().abs().max()]
    return (Q @ (Q.T @ v.double())).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["colors", "days"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 0, 1])
    ap.add_argument("--out", type=Path, default=OUT / "stage12_projection.json")
    a = ap.parse_args()
    load = lambda f: json.loads((RES / f).read_text())
    variants = {
        "orig": (load("stage1.json"), load("stage2_sae.json"), load("stage5b_causal.json")),
        "v2": ({k.replace("|bsf2|", "|bsf|"): v for k, v in load("stage6_bsf2.json").items()},
               {k.replace("|sae2|", "|sae|"): v for k, v in load("stage6_sae2.json").items()},
               load("stage5b_causal_v2.json")),
    }
    mdl, tok = load_model()
    run = Runner(mdl, tok)
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    for tname in a.tasks:
        T = Task(tname, tok)
        _, G, b, l0, _ = CFG[tname]
        for seed in a.seeds:
            S = load_splits(tname, seed); mu = S["train"].mean(0, keepdim=True)
            tr, te = split_idx(len(T.X), seed)
            pcs = torch.linalg.svd((S["train"] - mu).double(), full_matrices=False)[2].float()[:NPC]
            # replicate the Stage 5b random stream up to patch-pair sampling
            M_raw = [int((T.cls[tr] == c).sum()) >= 3 for c in range(T.nc)]
            have = [c for c in range(T.nc) if M_raw[c]]
            rng = np.random.default_rng(seed)
            tr_ok = [i for i in tr if T.cls[i] in have]
            for i in rng.choice(tr_ok, size=min(12, len(tr_ok)), replace=False):
                rng.choice([c for c in have if c != int(T.cls[i])], size=min(2, len(have) - 1), replace=False)
            cand = [i for i in te if T.cls[i] in have]; rng.shuffle(cand)
            elig, n_try = [], 0
            for i in cand:
                if len(elig) >= T.n_eval or n_try >= 120:
                    break
                n_try += 1
                L = run.logits(T.full(T.prompts[i]), T.pos(T.prompts[i]), torch.zeros(1, T.X.shape[1]), T.ids)[0]
                if int(L.argmax()) == T.ans[int(T.cls[i])]:
                    elig.append(i)
            pairs = []
            for i in elig:
                others = [j for j in elig if T.cls[j] != T.cls[i]]
                for j in (rng.choice(others, size=min(2, len(others)), replace=False) if others else []):
                    pairs.append((i, int(j)))
            for vname, (s1, s2, causal) in variants.items():
                key = f"{vname}|{tname}|{seed}"
                if key in out:
                    continue
                ref = causal[f"{tname}|{seed}"]
                bsf = train_bsf_cfg(S, tname, mu, s1[f"{tname}|bsf|{seed}"]["best"], seed)
                sae = train_sae_cfg(S, tname, mu, s2[f"{tname}|sae|{seed}"]["best"], seed)
                with torch.no_grad():
                    atoms = bsf.atoms().detach().cpu(); gam = bsf.gamma.detach().cpu(); bd = bsf.b_dec.detach().cpu()
                    dec = sae.decoder.weight.detach().cpu()
                    bsf_c = lambda x: ((x - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(x), G, b) * gam[None, :, None]
                    sae_c = lambda x: F.relu(sae.encoder((x - mu).to(DEV))).cpu()
                    R = (S["train"] - mu).to(DEV)
                    refit_now = {"bsf": [int(u) for u in greedy_refit(R, bsf_c(S["train"]).to(DEV), T.k // b)],
                                 "sae": [int(u) for u in greedy_refit(R, sae_c(S["train"]).to(DEV)[:, :, None], T.k)]}
                match = {n: refit_now[n] == ref["supports"]["refit"][n] for n in refit_now}
                vals = {}
                for i, j in pairs:
                    s, sc = int(T.cls[i]), int(T.cls[j]); xc, xk = T.X[i], T.X[j]
                    deltas, names = [torch.zeros(T.X.shape[1])], [None]
                    for st in ("refit", "causal"):
                        for n in ("pca", "sae", "bsf"):
                            u = ref["supports"][st][n]
                            if n == "bsf":
                                zc, zk = bsf_c(xc[None])[0], bsf_c(xk[None])[0]
                                code = torch.einsum("gb,gbd->d", (zc[u] - zk[u]) / gam[u][:, None], atoms[u])
                                span = atoms[u].reshape(len(u) * b, -1)
                            elif n == "sae":
                                code = (sae_c(xc[None])[0][u] - sae_c(xk[None])[0][u]) @ dec[:, u].T
                                span = dec[:, u].T
                            else:
                                code = ((xc - xk) @ pcs[u].T) @ pcs[u]
                                span = pcs[u]
                            for kind, d in (("code", code), ("proj", span_proj(span, xc - xk))):
                                deltas.append(d); names.append(f"{n}_{st}|{kind}")
                    L = run.logits(T.full(T.prompts[j]), T.pos(T.prompts[j]), torch.stack(deltas), T.ids)
                    ld = L[:, T.ans[s]] - L[:, T.ans[sc]]
                    Lc = run.logits(T.full(T.prompts[i]), T.pos(T.prompts[i]), torch.zeros(1, T.X.shape[1]), T.ids)[0]
                    ldc = Lc[T.ans[s]] - Lc[T.ans[sc]]
                    for nm, v in zip(names[1:], ld[1:]):
                        vals.setdefault(nm, []).append(float((v - ld[0]) / (ldc - ld[0] + 1e-9)))
                res = {n: float(np.mean(v)) for n, v in vals.items()}
                repro = {n: ref["patch"][n.split("|")[0]] for n in res if n.endswith("|code")}
                out[key] = {"patch": res, "stored": repro, "n_pairs": len(pairs), "refit_support_match": match}
                gap = max(abs(res[n] - repro[n]) for n in repro)
                print(key, f"pairs {len(pairs)} (stored {ref['n_patch']}) max |code - stored| {gap:.4f} match {match} "
                      + " ".join(f"{n}={v:.3f}" for n, v in res.items() if n.startswith(("sae", "bsf"))), flush=True)
                a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
