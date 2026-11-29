"""Do BSF blocks encode the label in their COORDINATES (not just their norm)?

For each manifold (seed 42, val-selected configs): per-block always-on coordinates c = gamma*D^T(x-b) (b dims).
Readout R^2 of the label (circular labels -> cos/sin targets) from: block coordinates, block norm only, and for
the SAE the best single feature and the best b features (greedy on train). Block/features picked on VAL, scored on TEST.
Readout = kNN regression (k=10, nonlinear) and Ridge (linear). Figure: test points in the best block's coordinate plane.
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.decomposition import PCA
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import CFG, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV
from experiments.common import OUT

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "experiments" / "final_results"
s1 = json.loads((RES / "stage1.json").read_text()); s2 = json.loads((RES / "stage2_sae.json").read_text())
MANS = ["colors", "days", "age", "years"]; SEED = 42
PERIOD = {"colors": 1.0, "days": 7.0}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def target(man, y, ref):
    if man in PERIOD:
        th = 2 * np.pi * y / PERIOD[man]; return np.stack([np.cos(th), np.sin(th)], 1)
    return ((y - ref.mean()) / ref.std())[:, None]


def r2(yt, yp):
    yp = np.asarray(yp).reshape(yt.shape)
    return float(1 - ((yt - yp) ** 2).sum() / max(((yt - yt.mean(0)) ** 2).sum(), 1e-12))


def score(Ztr, Ytr, Zte, Yte):
    kn = KNeighborsRegressor(n_neighbors=10).fit(Ztr, Ytr).predict(Zte)
    lin = Ridge(alpha=1.0).fit(Ztr, Ytr).predict(Zte)
    return r2(Yte, kn), r2(Yte, lin)


def greedy_feats(Z, Y, n):
    chosen = []
    for _ in range(n):
        best = max((u for u in range(Z.shape[1]) if u not in chosen),
                   key=lambda u: -((Y - Ridge(alpha=1.0).fit(Z[:, chosen + [u]], Y).predict(Z[:, chosen + [u]])) ** 2).sum())
        chosen.append(best)
    return chosen


out = {}; fig, axs = plt.subplots(2, len(MANS), figsize=(13, 6.6), constrained_layout=True); fig.patch.set_facecolor("#fcfcfb")
for c, man in enumerate(MANS):
    k, G, b, l0, _ = CFG[man]; S = load_splits(man, SEED); mu = S["train"].mean(0, keepdim=True)
    mb = train_bsf_cfg(S, man, mu, s1[f"{man}|bsf|{SEED}"]["best"], SEED); sae = train_sae_cfg(S, man, mu, s2[f"{man}|sae|{SEED}"]["best"], SEED)
    Y = {s: target(man, S[f"{s}_y"], S["train_y"]) for s in ("train", "val", "test")}
    with torch.no_grad():
        atoms = mb.atoms().to(DEV); bd = mb.b_dec
        bc = lambda x: (((x.to(DEV) - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(x), G, b) * mb.gamma[None, :, None]).cpu().numpy()
        sa = lambda x: F.relu(sae.encoder((x - mu).to(DEV))).cpu().numpy()
        B = {s: bc(S[s]) for s in ("train", "val", "test")}; A = {s: sa(S[s]) for s in ("train", "val", "test")}
    # BSF: best block by val kNN R2 (coords); also its norm-only score
    vb = [score(B["train"][:, g], Y["train"], B["val"][:, g], Y["val"])[0] for g in range(G)]; g = int(np.argmax(vb))
    nrm = lambda s: np.linalg.norm(B[s][:, g], axis=1, keepdims=True)
    coords = score(B["train"][:, g], Y["train"], B["test"][:, g], Y["test"])
    norm_only = score(np.hstack([nrm("train"), nrm("train") ** 2]), Y["train"], np.hstack([nrm("test"), nrm("test") ** 2]), Y["test"])
    # SAE: best single feature, and best b features (greedy on train, then scored on test)
    vs = [score(A["train"][:, [u]], Y["train"], A["val"][:, [u]], Y["val"])[0] for u in range(A["train"].shape[1])]; u1 = int(np.argmax(vs))
    single = score(A["train"][:, [u1]], Y["train"], A["test"][:, [u1]], Y["test"])
    fs = greedy_feats(A["train"], Y["train"], b); sb = score(A["train"][:, fs], Y["train"], A["test"][:, fs], Y["test"])
    out[man] = {"bsf_block": g, "bsf_coords_knn_ridge": coords, "bsf_norm_only_knn_ridge": norm_only,
                "sae_single_knn_ridge": single, "sae_best_b_feats_knn_ridge": sb, "b": b, "sae_feats": fs}
    print(man, json.dumps(out[man]), flush=True)
    yl = S["test_y"]; cmap = "hsv" if man == "colors" else "Blues"
    P = B["test"][:, g]; P = PCA(2).fit(B["train"][:, g]).transform(P) if b > 2 else P
    for row, (Z, ttl) in enumerate([(P, f"BSF block {g} coordinates (b={b})"), (A["test"][:, fs[:2]], f"SAE features {fs[:2]}")]):
        ax = axs[row, c]; ax.set_facecolor("#fcfcfb")
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=yl, cmap=cmap, s=14, edgecolors="#fcfcfb", linewidths=0.4)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        for s_ in ("left", "bottom"): ax.spines[s_].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_title(f"{man.capitalize()} · {ttl}", loc="left", color=INK, fontsize=9.5, fontweight="bold")
        if row == 0 or True: cb = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.05); cb.ax.tick_params(labelsize=7, colors=MUTED); cb.outline.set_visible(False)
fig.suptitle("Do the units encode the label? Test points in the best BSF block's coordinate plane (top) vs two best SAE features (bottom); colour = label",
             color=INK, fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "tuning_coords.png", dpi=150, facecolor=fig.get_facecolor())
(OUT / "tuning_coords.json").write_text(json.dumps(out, indent=1))
