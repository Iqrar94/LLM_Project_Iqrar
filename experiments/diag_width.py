"""Does a wider dictionary fix the concept-capture gap? BSF G blocks of size b vs SAE width G*b (both keep Stage-1 best hyper-params, no re-tuning).
Reports train-selected capture of the class-mean direction (refit-selected and oracle-selected) at fixed active budget k."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments import common
from experiments.common import CFG, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV
from experiments.stage3_refit import greedy_refit
from experiments.stage5b_causal import split_idx, RES
from experiments.diag_capture import classes, cmeans, orth, capture, oracle
from experiments.common import OUT

GRID = {"days": [(8, 2), (16, 2), (32, 2), (8, 4), (16, 4)], "colors": [(None, None), (2 * 8, 3)]}
def main(seeds=(42, 7, 123)):
    s1 = json.loads((RES / "stage1.json").read_text()); s2 = json.loads((RES / "stage2_sae.json").read_text()); out = {}
    for tname in ["days"]:
        X, cls = classes(tname); k0, G0, b0, l00, lab = CFG[tname]; k = k0
        for (G, b) in GRID[tname]:
            l0 = k // b; CFG[tname] = (k0, G, b, l0, lab)
            for seed in seeds:
                S = load_splits(tname, seed); mu = S["train"].mean(0, keepdim=True); tr, te = split_idx(len(X), seed)
                bsf = train_bsf_cfg(S, tname, mu, s1[f"{tname}|bsf|{seed}"]["best"], seed); sae = train_sae_cfg(S, tname, mu, s2[f"{tname}|sae|{seed}"]["best"], seed)
                with torch.no_grad():
                    atoms = bsf.atoms().detach().cpu(); gam = bsf.gamma.detach().cpu(); bd = bsf.b_dec.detach().cpu(); dec = sae.decoder.weight.detach().cpu()
                    Zb = (((S["train"] - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(tr), G, b) * gam[None, :, None]); Zs = F.relu(sae.encoder((S["train"] - mu).to(DEV))).cpu()
                    Rr = (S["train"] - mu).to(DEV); rb = greedy_refit(Rr, Zb.to(DEV), k // b); rs = greedy_refit(Rr, Zs.to(DEV)[:, :, None], k)
                    # held-out FVE with the full model (consistent metric): reconstruction of test rows
                    def fve(model, Xt, c):
                        xh = model(Xt.to(DEV))[0].detach().cpu() if c == "sae" else None
                D = cmeans(X[tr], cls[tr], mu[0]); Ub = [atoms[u] for u in range(G)]; Us = [dec[:, u][None] for u in range(dec.shape[1])]
                r = {"bsf_refit": capture(orth(torch.cat([Ub[u] for u in rb])), D), "bsf_oracle": capture(orth(torch.cat([Ub[u] for u in oracle(Ub, D, k // b)])), D),
                     "sae_refit": capture(orth(torch.cat([Us[u] for u in rs])), D), "sae_oracle": capture(orth(torch.cat([Us[u] for u in oracle(Us, D, k)])), D)}
                out[f"{tname}|G{G}b{b}|{seed}"] = r; print(tname, G, b, seed, {n: round(v, 2) for n, v in r.items()}, flush=True)
        CFG[tname] = (k0, G0, b0, l00, lab)
    (OUT / "diag_width.json").write_text(json.dumps(out, indent=1))
    for key in sorted({k.rsplit("|", 1)[0] for k in out}):
        v = [out[x] for x in out if x.startswith(key + "|")]; print(key, {n: round(float(np.mean([a[n] for a in v])), 2) for n in v[0]})
if __name__ == "__main__": main()
