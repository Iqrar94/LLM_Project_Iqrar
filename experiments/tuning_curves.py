"""Tuning-curve figure: unit activation vs label coordinate, best 3 BSF blocks vs best 3 SAE features.
Units are ranked on TRAIN by eta^2 (share of activation variance explained by 12 label bins); curves are
drawn on held-out TEST rows. One seed (42), val-selected configs from experiments/final_results.
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import CFG, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV
from experiments.common import OUT

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "experiments" / "final_results"
s1 = json.loads((RES / "stage1.json").read_text()); s2 = json.loads((RES / "stage2_sae.json").read_text())
MANS = ["colors", "days", "age", "years"]
XL = {"colors": "hue (0-1, circular)", "days": "day index (0=Mon)", "age": "age (years)", "years": "year"}
COL = ["#2a78d6", "#eb6834", "#1baf7a"]; INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
SEED, NB = 42, 12


def binner(ytr):
    """Bin index function: unique label values if <= 12 of them, else 12 train-quantile bins."""
    u = np.unique(ytr)
    if len(u) <= NB:
        return lambda y: np.abs(np.asarray(y)[:, None] - u[None]).argmin(1), len(u)
    edges = np.quantile(ytr, np.linspace(0, 1, NB + 1))
    return (lambda y: np.clip(np.digitize(y, edges[1:-1]), 0, NB - 1)), NB


def eta2(a, y, bf, nb):
    idx = bf(y); tot = ((a - a.mean(0)) ** 2).sum(0) + 1e-12; bet = 0
    for j in range(nb):
        m = idx == j
        if m.any(): bet = bet + m.sum() * (a[m].mean(0) - a.mean(0)) ** 2
    return bet / tot


def curve(a, y, bf, nb):
    idx = bf(y); ok = [j for j in range(nb) if (idx == j).any()]
    return np.array([y[idx == j].mean() for j in ok]), np.array([a[idx == j].mean(0) for j in ok])


out = {}; fig, axs = plt.subplots(len(MANS), 2, figsize=(10.5, 12.5), constrained_layout=True)
fig.patch.set_facecolor("#fcfcfb")
for r, man in enumerate(MANS):
    k, G, b, l0, _ = CFG[man]; S = load_splits(man, SEED); mu = S["train"].mean(0, keepdim=True)
    mb = train_bsf_cfg(S, man, mu, s1[f"{man}|bsf|{SEED}"]["best"], SEED)
    sae = train_sae_cfg(S, man, mu, s2[f"{man}|sae|{SEED}"]["best"], SEED)
    with torch.no_grad():
        atoms = mb.atoms().to(DEV); bd = mb.b_dec
        def bsf_act(x):
            x = x.to(DEV); z = (((x - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(x), G, b)) * mb.gamma[None, :, None]
            return z.norm(dim=2).cpu().numpy()
        def sae_act(x): return F.relu(sae.encoder((x - mu).to(DEV))).cpu().numpy()
        acts = {"BSF block": (bsf_act(S["train"]), bsf_act(S["test"])), "TopK SAE feature": (sae_act(S["train"]), sae_act(S["test"]))}
    ytr, yte = S["train_y"], S["test_y"]; bf, nb = binner(ytr)
    for c, (name, (atr, ate)) in enumerate(acts.items()):
        e = eta2(atr, ytr, bf, nb); top = np.argsort(-e)[:3]; ax = axs[r, c]
        cen, cur = curve(ate, yte, bf, nb); ymax = max(1e-9, np.nanmax(cur[:, top]))
        ax.set_facecolor("#fcfcfb"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for i, u in enumerate(top):
            ax.plot(cen, cur[:, u], color=COL[i], lw=2, marker="o", ms=5, mfc=COL[i], mec="#fcfcfb", mew=1.5,
                    label=f"unit {u} (eta² {e[u]:.2f})")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9); ax.set_xlabel(XL[man], color=MUTED, fontsize=9)
        ax.set_ylabel("mean activation (test)", color=MUTED, fontsize=9)
        ax.set_title(f"{man.capitalize()} · {name}s", loc="left", color=INK, fontsize=11, fontweight="bold", pad=26)
        ax.legend(frameon=False, fontsize=8, labelcolor=MUTED, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, columnspacing=1.0, handlelength=1.2)
        out[f"{man}|{name}"] = {"top_units": top.tolist(), "eta2": [float(e[u]) for u in top], "mean_top3_eta2": float(e[top].mean())}
        print(man, name, out[f"{man}|{name}"], flush=True)
fig.suptitle("Tuning curves: activation of the 3 most label-selective units (ranked on train, drawn on test)", color=INK, fontsize=12, x=0.01, ha="left")
fig.savefig(OUT / "tuning_curves.png", dpi=150, facecolor=fig.get_facecolor())
(OUT / "tuning_curves.json").write_text(json.dumps(out, indent=1))
