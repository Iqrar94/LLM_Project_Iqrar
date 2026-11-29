"""Stage 3: compactness of the learned geometry.

(1) Fixed-support capture: units (BSF blocks / SAE features) chosen GREEDILY ON TRAIN ONLY, then held-out
    reconstruction uses only those units (the model's own sparse codes restricted to the chosen units).
    Reported at equal ATOM counts (BSF: m blocks x b atoms; SAE: m*b features; PCA: m*b components)
    next to each model's adaptive (per-sample support) FVE.
(2) Single-unit readout: best single BSF block (b dims) vs best b SAE features, selected on val, scored on test.
(3) Intrinsic dimension (TwoNN, participation ratio, k90) of each manifold.
Models are retrained with the Stage-1/2 val-selected configs (same seeds/splits).
"""
import argparse, contextlib, io, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from concept_manifolds.bsf import GrassmannianBSF, train_bsf
from saes import BatchTopKSAE
from experiments.common import CFG, fve, load_splits

DEV = data.DEVICE
CACHE = data.CACHE_DIR


def train_bsf_cfg(S, man, mu, cfg, seed):
    _, G, b, l0, _ = CFG[man]
    init = cfg.split("init=")[1].split(",")[0]; lr = float(cfg.split("lr=")[1])
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    m = GrassmannianBSF(data.D_MODEL, G, b, l0).to(DEV); m.b_dec.data.copy_(mu.reshape(-1).to(DEV))
    if init == "data": m.init_from_data(S["train"])
    elif init == "pca":
        from experiments.common import pca_dirs
        V = pca_dirs(S["train"], mu, G * b).to(DEV); B = torch.linalg.qr(torch.randn(G, data.D_MODEL, b, device=DEV))[0]
        n_full = len(V) // b; B[:n_full] = V[:n_full * b].reshape(n_full, b, -1).permute(0, 2, 1); m.B_raw.data.copy_(B)
    with contextlib.redirect_stdout(io.StringIO()):
        train_bsf(m, S["train"], epochs=250, batch_size=min(32, len(S["train"])), lr=lr, snr=0.0, device=DEV,
                  log_every=250, init_bias=True)
    return m.eval()


def train_sae_cfg(S, man, mu, cfg, seed):
    k, G, b, _, _ = CFG[man]; width = max(16, G * b)
    lr = float(cfg.split("lr=")[1].split(",")[0]); steps = int(cfg.split("steps=")[1])
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    ctr = (S["train"] - mu).to(DEV)
    m = BatchTopKSAE(data.D_MODEL, width, k, device=DEV)
    with torch.no_grad():
        m.decoder.bias.zero_(); w = F.normalize(torch.randn(width, data.D_MODEL, device=DEV), dim=1)
        if "init=pca" in cfg:
            from experiments.common import pca_dirs
            V = F.normalize(pca_dirs(S["train"], mu, width).to(DEV), dim=1); w[:len(V)] = V
        m.encoder.weight.copy_(w); m.decoder.weight.copy_(w.T); m.encoder.bias.zero_()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(steps):
        bt = ctr[torch.randint(len(ctr), (min(32, len(ctr)),))]
        loss = F.mse_loss(m(bt)[0], bt); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            m.decoder.weight.div_(m.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))
    return m.eval()


def greedy_units(resid, z, atoms, n_units):
    """Greedy forward selection of units by train SSE reduction with fixed (non-refit) contributions.
    resid [N,d]; z [N,U,b] codes; atoms [U,b,d] orthonormal rows per unit. Returns ordered unit list."""
    r = resid.clone(); chosen = []
    for _ in range(n_units):
        proj = torch.einsum("nd,ubd->nub", r, atoms)                  # <r, atom_ub>
        gain = (2 * (proj * z).sum(-1) - (z ** 2).sum(-1)).sum(0)     # [U]
        gain[chosen] = -1e30
        u = int(gain.argmax()); chosen.append(u)
        r = r - torch.einsum("nb,bd->nd", z[:, u], atoms[u])
    return chosen


def fixed_fve(x, base, z, atoms, units, mu):
    keep = torch.zeros(z.shape[1], device=z.device); keep[units] = 1
    zf = z * keep[None, :, None]
    xh = base + torch.einsum("nub,ubd->nd", zf, atoms)
    return fve(x, xh.cpu(), mu)


def unit_readout(units_tr, units_va, units_te, ytr, yva, yte):
    """units_*: [N,U,b]. best unit by val R2 (fit on train); returns test R2 of that unit."""
    best, best_va = None, -1e9
    for u in range(units_tr.shape[1]):
        r = Ridge(alpha=1.0).fit(units_tr[:, u], ytr)
        v = 1 - ((yva - r.predict(units_va[:, u])) ** 2).sum() / max(((yva - yva.mean()) ** 2).sum(), 1e-12)
        if v > best_va: best, best_va = u, v
    r = Ridge(alpha=1.0).fit(units_tr[:, best], ytr)
    return float(1 - ((yte - r.predict(units_te[:, best])) ** 2).sum() / max(((yte - yte.mean()) ** 2).sum(), 1e-12)), best


def intrinsic_dims(X):
    X = X.numpy() - X.numpy().mean(0)
    ev = PCA(n_components=min(len(X) - 1, 200)).fit(X).explained_variance_
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    k90 = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1)
    d, _ = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)
    mu = d[:, 2] / np.maximum(d[:, 1], 1e-12); mu = mu[np.isfinite(mu) & (mu > 1)]
    return {"twonn": float(len(mu) / np.log(mu).sum()), "participation_ratio": pr, "k90": k90}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifolds", nargs="+", default=list(CFG))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    s1 = json.loads((CACHE.parent / "experiments" / "final_results" / "stage1.json").read_text()); s2 = json.loads((CACHE.parent / "experiments" / "final_results" / "stage2_sae.json").read_text())
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for man in a.manifolds:
        k, G, b, l0, _ = CFG[man]
        for sd in a.seeds:
            if f"{man}|{sd}" in res: continue
            S = load_splits(man, sd); mu = S["train"].mean(0, keepdim=True)
            out = {"intrinsic": intrinsic_dims(S["train"])}
            # ---- BSF ----
            m = train_bsf_cfg(S, man, mu, s1[f"{man}|bsf|{sd}"]["best"], sd)
            with torch.no_grad():
                atoms = m.atoms().to(DEV); bd = m.b_dec
                def codes(x):
                    x = x.to(DEV); return m(x)[1], x
                ztr, xtr = codes(S["train"]); zte, xte = codes(S["test"])
                out["bsf_adaptive"] = fve(S["test"], m(xte)[0].cpu(), mu)
                order = greedy_units(xtr - bd, ztr, atoms, G)
                out["bsf_fixed"] = {}
                for mblocks in range(1, G + 1):
                    if mblocks * b > 4 * k: break
                    out["bsf_fixed"][mblocks * b] = fixed_fve(S["test"], bd[None].expand(len(xte), -1), zte, atoms, order[:mblocks], mu)
                zva = m(S["val"].to(DEV))[1]
                full = lambda xx: (((xx - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(xx), G, b)) * m.gamma[None, :, None]
                zf_tr, zf_te = full(xtr), full(xte)
                order_on = greedy_units(xtr - bd, zf_tr, atoms, G)
                out["bsf_fixed_on"] = {mb * b: fixed_fve(S["test"], bd[None].expand(len(xte), -1), zf_te, atoms, order_on[:mb], mu)
                                       for mb in range(1, G + 1) if mb * b <= 4 * k}
            r2, ub = unit_readout(ztr.cpu().numpy(), zva.cpu().numpy(), zte.cpu().numpy(), S["train_y"], S["val_y"], S["test_y"])
            out["bsf_best_block_r2"] = r2
            # ---- SAE ----
            sae = train_sae_cfg(S, man, mu, s2[f"{man}|sae|{sd}"]["best"], sd)
            with torch.no_grad():
                c = lambda x: (x - mu).to(DEV)
                ztr_s, zte_s = sae.encode(c(S["train"])), sae.encode(c(S["test"]))
                zva_s = sae.encode(c(S["val"]))
                dec = sae.decoder.weight.T.contiguous()                           # [U,d]
                atoms_s = dec[:, None, :]; zs_tr = ztr_s[:, :, None]; zs_te = zte_s[:, :, None]
                out["sae_adaptive"] = fve(S["test"], sae.decode(zte_s).cpu() + mu, mu)
                order_s = greedy_units(c(S["train"]), zs_tr, atoms_s, min(4 * k, dec.shape[0]))
                base = torch.zeros(len(S["test"]), data.D_MODEL, device=DEV)
                out["sae_fixed"] = {}
                for n_at in sorted({b * j for j in range(1, 4 * k // b + 1)} | {k}):
                    if n_at > len(order_s): continue
                    xt = c(S["test"]); keep = torch.zeros(zte_s.shape[1], device=DEV); keep[order_s[:n_at]] = 1
                    xh = (zte_s * keep) @ dec
                    out["sae_fixed"][n_at] = fve(S["test"], xh.cpu() + mu, mu)
            with torch.no_grad():
                pre_tr = F.relu(sae.encoder(c(S["train"]))); pre_te = F.relu(sae.encoder(c(S["test"])))
                order_on_s = greedy_units(c(S["train"]), pre_tr[:, :, None], atoms_s, min(4 * k, dec.shape[0]))
                out["sae_fixed_on"] = {}
                for n_at in sorted({b * j for j in range(1, 4 * k // b + 1)} | {k}):
                    if n_at > len(order_on_s): continue
                    keep = torch.zeros(pre_te.shape[1], device=DEV); keep[order_on_s[:n_at]] = 1
                    out["sae_fixed_on"][n_at] = fve(S["test"], ((pre_te * keep) @ dec).cpu() + mu, mu)
            fr = np.stack([zs_tr.cpu().numpy()[:, :, :], ], 0)[0]; fv = zva_s.cpu().numpy()[:, :, None]; fe = zs_te.cpu().numpy()
            r2s, _ = unit_readout(fr, fv, fe, S["train_y"], S["val_y"], S["test_y"])
            out["sae_best_feature_r2"] = r2s
            # ---- PCA (fixed by construction) ----
            P = PCA(n_components=min(4 * k, len(S["train"]) - 1)).fit((S["train"] - mu).numpy()); C = torch.from_numpy(P.components_).float()
            out["pca_fixed"] = {n: fve(S["test"], (S["test"] - mu) @ C[:n].T @ C[:n] + mu, mu) for n in sorted({b * j for j in range(1, 4 * k // b + 1)} | {k}) if n <= len(C)}
            res[f"{man}|{sd}"] = out
            a.out.write_text(json.dumps(res, indent=1))
            kb = b * round(k / b)
            print(f"{man:12s} s={sd:3d} dim: twonn {out['intrinsic']['twonn']:.1f} PR {out['intrinsic']['participation_ratio']:.1f} k90 {out['intrinsic']['k90']} | "
                  f"adaptive BSF {out['bsf_adaptive']:.3f} SAE {out['sae_adaptive']:.3f} | fixed@{k}: BSF {out['bsf_fixed'].get(kb, float('nan')):.3f} "
                  f"SAE {out['sae_fixed'].get(k, float('nan')):.3f} | ALWAYS-ON BSF {out['bsf_fixed_on'].get(kb, float('nan')):.3f} SAE {out['sae_fixed_on'].get(k, float('nan')):.3f} | PCA {out['pca_fixed'].get(k, float('nan')):.3f} | 1-unit R2 BSF {r2:.2f} SAE {r2s:.2f}", flush=True)


if __name__ == "__main__":
    main()
