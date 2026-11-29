"""Stage 11 summary (EXPLORATORY, validation FVE only). Base budget comes from Stage 10 screening."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import CFG
from experiments.stage10_encoders import METHODS, ROOT, SCREEN_SEEDS, frozen_recipes, load_dir
from experiments.stage11_budget_explore import BLOCKS
from experiments.common import OUT

RES = ROOT / "experiments" / "final_results"


def main():
    screen = json.loads((RES / "stage10_screen.json").read_text())
    recipes, sweep = frozen_recipes(screen), load_dir(ROOT / "cache" / "stage11")
    (OUT / "stage11_budget.json").write_text(json.dumps(sweep, indent=1))
    lines = ["| manifold | active blocks (k) | SAE val | BSF val | BSF - SAE | BSF ahead in seeds |", "|" + "---|" * 6]
    lead = []
    for man in CFG:
        _, _, b, l0_base, _ = CFG[man]
        for l0 in sorted(set(BLOCKS) | {l0_base}):
            def val(meth, s):
                if l0 == l0_base:
                    return max(screen[f"{man}|{meth}|{recipes[f'{man}|{meth}']}|{s}"].values())
                r = sweep.get(f"{man}|{meth}|{l0}|{s}")
                return max(r["val"].values()) if r else None
            seeds = [s for s in SCREEN_SEEDS if all(val(m, s) is not None for m in METHODS)]
            if not seeds:
                continue
            v = {m: np.array([val(m, s) for s in seeds]) for m in METHODS}
            d = v["bsf"] - v["sae"]
            tag = " (base)" if l0 == l0_base else ""
            lines.append(f"| {man} | {l0} ({l0 * b}){tag} | {v['sae'].mean():.3f} | {v['bsf'].mean():.3f} | "
                         f"{d.mean():+.3f} | {(d > 0).sum()}/{len(d)} |")
            if len(d) == len(SCREEN_SEEDS) and np.all(d > 0):
                lead.append(f"{man} at {l0} blocks ({d.mean():+.3f})")
    text = "\n".join(lines) + "\n\nBSF ahead in every screening seed: " + (", ".join(lead) or "none") + \
        "\n\nExploratory: validation rows of Stage 10 screening splits; no test rows; leads are hypotheses only.\n"
    (OUT / "stage11_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
