"""Label-free fix candidate: initialise BSF frames from consecutive pairs of top principal components (init=pca).
Same training, same lr (Stage-1 best config), same G/b as the original BSF. Reports concept capture and held-out FVE."""
import contextlib, io, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from concept_manifolds.bsf.language_bsf import GrassmannianBSF
from experiments.common import CFG, load_splits, fve
from experiments.stage3_geometry import train_bsf_cfg, DEV
from experiments.stage3_refit import greedy_refit
from experiments.stage5b_causal import split_idx, RES
from experiments.diag_capture import classes, cmeans, orth, capture, oracle
import experiments.stage3_geometry as sg
from experiments.common import OUT

def train_bsf_pca(S, man, mu, cfg, seed):
    _, G, b, l0, _ = CFG[man]; lr = float(cfg.split("lr=")[1])
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    m = GrassmannianBSF(data.D_MODEL, G, b, l0).to(DEV); m.b_dec.data.copy_(mu.reshape(-1).to(DEV))
    with torch.no_grad():
        V = torch.linalg.svd((S["train"] - mu).double(), full_matrices=False)[2].float()[:G * b]
        m.B_raw.data.copy_(V.reshape(G, b, -1).permute(0, 2, 1).to(DEV))
    with contextlib.redirect_stdout(io.StringIO()):
        sg.train_bsf(m, S["train"], epochs=250, batch_size=min(32, len(S["train"])), lr=lr, snr=0.0, device=DEV, log_every=250, init_bias=True)
    return m.eval()

def main(seeds=(42, 7, 123, 0, 1)):
    s1 = json.loads((RES / "stage1.json").read_text()); out = {}
    for tname in ["days", "colors"]:
        X, cls = classes(tname); _, G, b, l0, _ = CFG[tname]; k = 8 if tname == "days" else 9
        for seed in seeds:
            S = load_splits(tname, seed); mu = S["train"].mean(0, keepdim=True); tr, te = split_idx(len(X), seed); D = cmeans(X[tr], cls[tr], mu[0]); r = {}
            for nm, mk in [("orig", lambda: train_bsf_cfg(S, tname, mu, s1[f"{tname}|bsf|{seed}"]["best"], seed)), ("pca", lambda: train_bsf_pca(S, tname, mu, s1[f"{tname}|bsf|{seed}"]["best"], seed))]:
                m = mk()
                with torch.no_grad():
                    atoms = m.atoms().detach().cpu(); gam = m.gamma.detach().cpu(); bd = m.b_dec.detach().cpu()
                    Z = (((S["train"] - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(tr), G, b) * gam[None, :, None]); Rr = (S["train"] - mu).to(DEV)
                    ru = greedy_refit(Rr, Z.to(DEV), k // b); xh = m(S["test"].to(DEV)); xh = (xh[0] if isinstance(xh, tuple) else xh).detach().cpu()
                Ub = [atoms[u] for u in range(G)]
                r[nm] = {"refit": capture(orth(torch.cat([Ub[u] for u in ru])), D), "oracle": capture(orth(torch.cat([Ub[u] for u in oracle(Ub, D, k // b)])), D), "fve": float(fve(S["test"], xh, mu))}
            out[f"{tname}|{seed}"] = r; print(tname, seed, {n: {a: round(c, 3) for a, c in v.items()} for n, v in r.items()}, flush=True)
    (OUT / "diag_pcainit.json").write_text(json.dumps(out, indent=1))
    for t in ["days", "colors"]:
        ks = [x for x in out if x.startswith(t)]
        print(t, {n: {a: round(float(np.mean([out[x][n][a] for x in ks])), 3) for a in out[ks[0]][n]} for n in ("orig", "pca")})
if __name__ == "__main__": main()
