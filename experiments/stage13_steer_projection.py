"""Stage 13 control: steering with the code edit vs the orthogonal-projection edit on the stored Stage 5b supports.

  code : Stage 5b "shift" edit (reproduction check against the stored hit rate)
  proj : P_S (mean_t - mean_s), mean_c = mean training activation of class c, P_S = projector onto the support's atoms
Supports are read from the Stage 5b result files; eval prompts replicate Stage 5b by consuming the same random stream.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import CFG, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV
from experiments.stage5_steering import load_model
from experiments.stage5b_causal import Runner, Task, split_idx, NPC, RES
from experiments.stage12_projection import span_proj
from experiments.common import OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["colors", "days"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 0, 1])
    ap.add_argument("--out", type=Path, default=OUT / "stage13_steer_projection.json")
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
        _, G, b, _, _ = CFG[tname]
        for seed in a.seeds:
            S = load_splits(tname, seed); mu = S["train"].mean(0, keepdim=True)
            tr, te = split_idx(len(T.X), seed); Xtr, ctr = T.X[tr], T.cls[tr]
            pcs = torch.linalg.svd((S["train"] - mu).double(), full_matrices=False)[2].float()[:NPC]
            have = [c for c in range(T.nc) if (ctr == c).sum() >= 3]
            raw = {c: Xtr[ctr == c].mean(0) for c in have}
            # replicate the Stage 5b random stream up to eval-prompt selection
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
                    codes = {"bsf": bsf_c, "sae": sae_c, "pca": lambda x: (x - mu) @ pcs.T}
                    M = {n: {c: f(Xtr)[ctr == c].mean(0) for c in have} for n, f in codes.items()}
                hits = {}
                for i in elig:
                    s = int(T.cls[i]); zc = {n: f(T.X[i][None])[0] for n, f in codes.items()}
                    deltas, meta = [], []
                    for t in have:
                        if t == s:
                            continue
                        for st in ("refit", "causal"):
                            for n in ("pca", "sae", "bsf"):
                                u = ref["supports"][st][n]; z = zc[n]
                                if n == "bsf":
                                    code = torch.einsum("gb,gbd->d", (M[n][t][u] - M[n][s][u]) / gam[u][:, None], atoms[u])
                                    span = atoms[u].reshape(len(u) * b, -1)
                                elif n == "sae":
                                    code = (F.relu(z[u] + M[n][t][u] - M[n][s][u]) - z[u]) @ dec[:, u].T
                                    span = dec[:, u].T
                                else:
                                    code = (M[n][t][u] - M[n][s][u]) @ pcs[u]
                                    span = pcs[u]
                                for kind, d in (("code", code), ("proj", span_proj(span, raw[t] - raw[s]))):
                                    deltas.append(d); meta.append((f"{n}_{st}|{kind}", t))
                    L = run.logits(T.full(T.prompts[i]), T.pos(T.prompts[i]), torch.stack(deltas), T.ids)
                    for (nm, t), row in zip(meta, L):
                        hits.setdefault(nm, []).append(int(row.argmax() == T.ans[t]))
                res = {n: float(np.mean(v)) for n, v in hits.items()}
                repro = {n: ref["steer"][n.split("|")[0] + "|shift"]["hit"] for n in res if n.endswith("|code")}
                gap = max(abs(res[n] - repro[n]) for n in repro)
                out[key] = {"hit": res, "stored": repro, "n_eval": len(elig)}
                print(key, f"eval {len(elig)} (stored {ref['n_eval']}) max |code - stored| {gap:.4f} "
                      + " ".join(f"{n}={v:.3f}" for n, v in res.items() if n.startswith(("sae", "bsf"))), flush=True)
                a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
