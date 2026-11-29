"""Merge Stage 7/8 shards and apply the pre-registered verdict rule (works on partial results too)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import OUT

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "final_results"
VARIANTS = ("global", "local", "adaptive")
N_SEEDS = 5


def merge(stage):
    out = {}
    for f in sorted((ROOT / "cache" / stage).glob("*.json")):
        out.update(json.loads(f.read_text()))
    return out


def verdict(diff):
    """diff: {seed: variant - SAE}. Needs all 5 seeds."""
    d = np.array(list(diff.values()))
    if len(d) < N_SEEDS:
        return f"{d.mean():+.3f} ({len(d)}/{N_SEEDS} seeds)" if len(d) else "-"
    clear = abs(d.mean()) > 2 * d.std(ddof=1) and (np.all(d > 0) or np.all(d < 0))
    return f"{d.mean():+.3f} {('WIN' if d.mean() > 0 else 'LOSS') if clear else 'tie'}"


def table(res, base, cond, metric, base_tag):
    seeds = sorted({int(k.split("|")[-1]) for k in res})
    rows = []
    for c in cond:
        cells = []
        for v in VARIANTS:
            diff = {s: res[f"{c}|{v}|{s}"][metric] - base[f"{c}|{base_tag}|{s}"][metric]
                    for s in seeds if f"{c}|{v}|{s}" in res and f"{c}|{base_tag}|{s}" in base}
            cells.append(verdict(diff))
        means = []
        for m, src in [(base_tag, base)] + [(v, res) for v in VARIANTS]:
            x = [src[f"{c}|{m}|{s}"][metric] for s in seeds if f"{c}|{m}|{s}" in src and f"{c}|{VARIANTS[0]}|{s}" in res]
            means.append(f"{np.mean(x):.3f}" if x else "-")
        rows.append(f"| {c} | " + " | ".join(means + cells) + " |")
    head = (f"| condition | SAE | global | local | adaptive | global - SAE | local - SAE | adaptive - SAE |\n"
            f"|{'---|' * 8}")
    return head + "\n" + "\n".join(rows)


def main():
    text = []
    r7 = merge("stage7")
    if r7:
        (OUT / "stage7_synthetic.json").write_text(json.dumps(r7, indent=1))
        cond = sorted({k.rsplit("|", 2)[0] for k in r7})
        for metric, title in (("test", "test FVE"), ("clean", "FVE vs clean signal"), ("recovery", "subspace recovery")):
            text.append(f"## Stage 7, {title} ({len(r7)}/600 runs)\n\n" + table(r7, r7, cond, metric, "sae"))
    r8 = merge("stage8")
    if r8:
        (OUT / "stage8_variants.json").write_text(json.dumps(r8, indent=1))
        sae = json.loads((RES / "stage6_sae2.json").read_text())
        cond = list(dict.fromkeys(k.split("|")[0] for k in r8))
        text.append(f"## Stage 8, real manifolds, test FVE vs SAE-v2 ({len(r8)}/120 runs)\n\n"
                    + table(r8, sae, cond, "test", "sae2"))
    report = "\n\n".join(text)
    (OUT / "stage78_report.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
