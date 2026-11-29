"""Vector figures for the ACL paper, built only from experiments/final_results/*.json.

Run from the repository root:  python paper_acl/make_figures.py
Figure 2b needs paper_acl/figdata/colors_block.json (see paper_acl/export_colors_block.py).
"""
import colorsys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "experiments" / "final_results"
OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
load = lambda f: json.loads((RES / f).read_text())
SEEDS = [0, 1, 7, 42, 123]
BSF, SAE, PCA, INK, GRID = "#2a78d6", "#eb6834", "#6b6a66", "#111111", "#dddcd8"
NAMES = {"years": "Years", "days": "Days", "colors": "Colors", "geography": "Geogr.", "age": "Age",
         "formality": "Formal.", "sent_length": "Length", "temperature": "Temp."}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": "#555555",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "hatch.linewidth": 0.5})


def clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=0.5); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_reconstruction():
    """(a) paired BSF-SAE test FVE under three protocols; (b) exploratory budget sweep (validation)."""
    s1, s2 = load("stage1.json"), load("stage2_sae.json")
    b2, a2, c10 = load("stage6_bsf2.json"), load("stage6_sae2.json"), load("stage10_confirm.json")
    mans = list(NAMES)
    series = [
        ("Base", "o", [[s1[f"{m}|bsf|{s}"]["test"] - s2[f"{m}|sae|{s}"]["test"] for s in SEEDS] for m in mans]),
        ("+PCA init", "s", [[b2[f"{m}|bsf2|{s}"]["test"] - a2[f"{m}|sae2|{s}"]["test"] for s in SEEDS] for m in mans]),
        ("+encoders (new splits)", "^", [[c10[f"{m}|bsf|{s}"]["test"] - c10[f"{m}|sae|{s}"]["test"]
                                          for s in (11, 23, 57, 101, 202)] for m in mans]),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.15), gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.28})
    x = np.arange(len(mans))
    for i, (lab, mk, vals) in enumerate(series):
        v = np.array(vals)
        ax.errorbar(x + (i - 1) * 0.23, v.mean(1), yerr=v.std(1, ddof=1), fmt=mk, ms=4, lw=0.8, capsize=1.5,
                    color=[INK, "#2a78d6", "#8a3ffc"][i], mfc=["white", "#2a78d6", "#8a3ffc"][i], label=lab)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(x, [NAMES[m] for m in mans])
    ax.set_ylabel(r"$\Delta$FVE (BSF $-$ SAE)"); clean(ax)
    ax.set_ylim(-0.058, 0.043)
    ax.legend(frameon=False, ncol=3, loc="upper center", handletextpad=0.2, columnspacing=0.8, borderaxespad=0.0)
    ax.set_title("(a) Held-out reconstruction, 5 seeds", fontsize=8, loc="left")

    sweep, screen = load("stage11_budget.json"), load("stage10_screen.json")
    cfg_b = {"years": 2, "days": 2, "colors": 3, "geography": 3, "age": 2, "formality": 2, "sent_length": 2, "temperature": 2}
    recipes = {}
    for m in mans:
        for meth in ("sae", "bsf"):
            score = {}
            for r in ("tied-topk", "untied-topk", "tied-pursuit", "untied-pursuit"):
                score[r] = np.mean([max(screen[f"{m}|{meth}|{r}|{s}"].values()) for s in (42, 7, 123)])
            recipes[(m, meth)] = max(score, key=score.get)
    styles = {"years": ("o", "-"), "days": ("s", "-"), "colors": ("^", "-"), "geography": ("D", "-"),
              "age": ("v", "--"), "formality": ("P", "--"), "sent_length": ("X", "--"), "temperature": ("*", "--")}
    shades = {"years": "#08306b", "days": "#2a78d6", "colors": "#eb6834", "geography": "#8c2d04",
              "age": "#6b6a66", "formality": "#8a3ffc", "sent_length": "#1b7f5a", "temperature": "#a8a7a2"}
    for m in mans:
        base = 3 if cfg_b[m] == 3 else 4
        pts = []
        for l0 in sorted({1, 2, base, 6}):
            def val(meth, s):
                if l0 == base:
                    return max(screen[f"{m}|{meth}|{recipes[(m, meth)]}|{s}"].values())
                return max(sweep[f"{m}|{meth}|{l0}|{s}"]["val"].values())
            pts.append((l0, np.mean([val("bsf", s) - val("sae", s) for s in (42, 7, 123)])))
        bx.plot(*zip(*pts), marker=styles[m][0], ls=styles[m][1], ms=3.5, lw=0.9, color=shades[m], label=NAMES[m])
    bx.axhline(0, color=INK, lw=0.7)
    bx.set_yscale("symlog", linthresh=0.02)
    bx.set_yticks([-0.2, -0.1, -0.05, -0.02, -0.01, 0], ["-0.2", "-0.1", "-0.05", "-0.02", "-0.01", "0"])
    bx.set_xticks([1, 2, 3, 4, 6]); bx.set_xlabel("active blocks"); clean(bx); bx.set_ylabel(r"$\Delta$FVE", labelpad=1)
    bx.set_ylim(-0.35, 0.012)
    bx.legend(frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.8, labelspacing=0.3)
    bx.set_title("(b) Active budget (validation)", fontsize=8, loc="left")
    save(fig, "fig_reconstruction")


def fig_geometry():
    """(a) Colors compactness under refit selection (5 seeds); (b) hue read from one block's coordinates."""
    rf = load("stage3_refit.json")
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.0), gridspec_kw={"width_ratios": [1.5, 1, 1], "wspace": 0.42})
    ax = axs[0]
    for kind, lab, col, mk, ls in (("pca", "PCA", PCA, "D", ":"), ("bsf_on", "BSF", BSF, "o", "-"), ("sae_on", "SAE", SAE, "s", "--")):
        ms = [3, 6, 9, 12, 15, 18, 21, 24]
        v = np.array([[rf[f"colors|{s}"][kind][str(m)] for s in SEEDS] for m in ms])
        ax.errorbar(ms, v.mean(1), yerr=v.std(1, ddof=1), marker=mk, ms=3.5, lw=1.2, ls=ls, color=col, capsize=1.5, label=lab)
    ax.axvline(9, color=GRID, lw=0.8, zorder=0)
    ax.set_xticks([3, 6, 9, 12, 15, 18, 21, 24]); ax.set_xlabel("atoms in fixed support"); ax.set_ylabel("held-out FVE")
    clean(ax); ax.legend(frameon=False, loc="lower right")
    ax.set_title("(a) Colors: compactness", fontsize=8, loc="left")
    f = HERE / "figdata" / "colors_block.json"
    d = json.loads(f.read_text())
    hue = np.array(d["hue"]); cols = [colorsys.hls_to_rgb(h, 0.5, 0.75) for h in hue]
    for ax, key, title, lab in ((axs[1], "bsf", "(b) One BSF block", ("PC 1", "PC 2")),
                                (axs[2], "sae", "(c) Two SAE features", ("feature A", "feature B"))):
        z = np.array(d[key])
        ax.scatter(z[:, 0], z[:, 1], c=cols, s=5, linewidths=0)
        ax.set_xlabel(lab[0], labelpad=1); ax.set_ylabel(lab[1], labelpad=1); ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=8, loc="left")
    save(fig, "fig_geometry")


def fig_causal():
    """Patching recovery with reconstruction-selected supports, code edit vs projection edit."""
    d = load("stage12_projection.json")
    o = load("stage5b_causal.json")
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.0), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, task, title in zip(axs, ("days", "colors"), ("(a) Days", "(b) Colors")):
        groups = [("orig", "base"), ("v2", "+PCA init")]
        x = 0; ticks = []
        for var, glab in groups:
            for meth, col in (("bsf", BSF), ("sae", SAE)):
                for j, (kind, hatch) in enumerate((("code", ""), ("proj", "////"))):
                    v = np.array([d[f"{var}|{task}|{s}"]["patch"][f"{meth}_refit|{kind}"] for s in SEEDS])
                    ax.bar(x, v.mean(), 0.85, yerr=v.std(ddof=1), color=col if kind == "code" else "white",
                           edgecolor=col, linewidth=0.8, hatch=hatch, error_kw={"lw": 0.7, "capsize": 1.5},
                           label=f"{meth.upper()}, {'code' if kind == 'code' else 'projection'} edit")
                    ax.text(x, v.mean() + v.std(ddof=1) + 0.022, f"{v.mean():.2f}".lstrip("0"), ha="center", fontsize=6)
                    x += 1
                x += 0.15
            ticks.append((x - 2.3, glab)); x += 0.8
        for key, lab, ls in (("full", "full patch", "-"), ("pca_refit", "PCA", "--"), ("random", "random", ":")):
            val = np.mean([o[f"{task}|{s}"]["patch"][key] for s in SEEDS])
            ax.axhline(val, color=INK if key != "pca_refit" else PCA, lw=0.8, ls=ls, label=lab, zorder=1)
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks]); ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=8, loc="left"); clean(ax); ax.set_ylim(0, 0.76)
    axs[0].set_ylabel("patching recovery")
    h, l = axs[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14),
               columnspacing=1.0, handlelength=1.8)
    save(fig, "fig_causal")


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ["reconstruction", "geometry", "causal"]:
        globals()[f"fig_{name}"]()
        print("wrote", name)
