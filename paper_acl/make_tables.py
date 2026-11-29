"""Write the causal tables from experiments/final_results/*.json (no hand-typed numbers).

Run from the repository root:  python paper_acl/make_tables.py
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "experiments" / "final_results"
OUT = HERE / "tables"; OUT.mkdir(exist_ok=True)
load = lambda f: json.loads((RES / f).read_text())
SEEDS = [0, 1, 7, 42, 123]
COLS = [(var, task, st) for task in ("days", "colors") for var in ("orig", "v2") for st in ("refit", "causal")]


def verdict(d):
    if abs(d.mean()) > 2 * d.std(ddof=1) and (np.all(d > 0) or np.all(d < 0)):
        return "W" if d.mean() > 0 else "L"
    return "T"


def fmt(v):
    s = f"{v:.2f}"
    return s.replace("0.", ".", 1)


def causal_rows(src, field, name):
    """Rows of one panel (patching or steering); also prints a summary used to check the text."""
    d = load(src)
    vals = lambda var, task, st, m, kind: np.array([d[f"{var}|{task}|{s}"][field][f"{m}_{st}|{kind}"] for s in SEEDS])
    lines = []
    row = lambda a, b, cells: lines.append(" & ".join([a, b] + cells[:4] + [""] + cells[4:]) + r" \\")
    row("PCA", "either", [fmt(vals(v, t, s, "pca", "proj").mean()) for v, t, s in COLS])
    for kind, lab in (("code", "code"), ("proj", "proj.")):
        lines.append(r"\midrule")
        for m in ("bsf", "sae"):
            row(m.upper(), lab, [fmt(vals(v, t, s, m, kind).mean()) for v, t, s in COLS])
        cells = []
        for v, t, s in COLS:
            df = vals(v, t, s, "bsf", kind) - vals(v, t, s, "sae", kind)
            w = verdict(df)
            txt = rf"${'+' if df.mean() >= 0 else '-'}${fmt(abs(df.mean()))}\,{w}"
            cells.append(txt if w == "T" else r"\textbf{" + txt + "}")
        row(r"$\Delta$", lab, cells)
    # summary for checking the text
    for v, t, s in COLS:
        out = [f"{name} {v:4} {t:6} {s:6}"]
        for kind in ("code", "proj"):
            B, S = vals(v, t, s, "bsf", kind), vals(v, t, s, "sae", kind)
            out.append(f"{kind}: B {B.mean():.3f} S {S.mean():.3f} d {(B - S).mean():+.3f} {verdict(B - S)}")
        out.append(f"PCA {vals(v, t, s, 'pca', 'proj').mean():.3f} maxBSFseed|code-proj| "
                   f"{np.abs(vals(v, t, s, 'bsf', 'code') - vals(v, t, s, 'bsf', 'proj')).max():.4f}")
        print(" | ".join(out))
    return lines


if __name__ == "__main__":
    head = [r"\begin{tabular}{@{}ll cc cc c cc cc@{}}", r"\toprule",
            r" & & \multicolumn{4}{c}{Days} & & \multicolumn{4}{c}{Colors} \\",
            r"\cmidrule(lr){3-6}\cmidrule(l){8-11}",
            r" & & \multicolumn{2}{c}{Base} & \multicolumn{2}{c}{+PCA init} & & \multicolumn{2}{c}{Base} & \multicolumn{2}{c}{+PCA init} \\",
            r"Support & Edit & Rec & Cau & Rec & Cau & & Rec & Cau & Rec & Cau \\", r"\midrule"]
    panel = lambda t: [r"\multicolumn{11}{@{}l}{\emph{" + t + r"}} \\[1pt]"]
    body = (panel("(a) Activation patching: logit-difference recovery") + causal_rows("stage12_projection.json", "patch", "patch")
            + [r"\midrule", r"\midrule"] + panel("(b) Steering: target-answer hit rate")
            + causal_rows("stage13_steer_projection.json", "hit", "steer"))
    (OUT / "causal.tex").write_text("\n".join(head + body + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    o = {k: load("stage5b_causal.json")[k] for k in load("stage5b_causal.json")}
    for t in ("days", "colors"):
        for key in ("full", "random"):
            print(t, key, "patch", round(np.mean([o[f"{t}|{s}"]["patch"][key] for s in SEEDS]), 3),
                  "steer", round(np.mean([o[f"{t}|{s}"]["steer"][f"{key}|shift"]["hit"] for s in SEEDS]), 3))
        print(t, "eval", [o[f"{t}|{s}"]["n_eval"] for s in SEEDS], "elig", [round(o[f"{t}|{s}"]["elig_rate"], 2) for s in SEEDS])
