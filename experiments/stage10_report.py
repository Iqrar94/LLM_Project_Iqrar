"""Confirmation verdicts for Stage 10 (pre-registered rule)."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import CFG
from experiments.stage10_encoders import CONFIRM_SEEDS, ROOT, frozen_recipes, load_dir
from experiments.common import OUT

RES = ROOT / "experiments" / "final_results"


def main():
    screen, conf = load_dir(ROOT / "cache" / "stage10" / "screen"), load_dir(ROOT / "cache" / "stage10" / "confirm")
    (OUT / "stage10_screen.json").write_text(json.dumps(screen, indent=1))
    (OUT / "stage10_confirm.json").write_text(json.dumps(conf, indent=1))
    recipes = frozen_recipes(screen)
    lines = ["| manifold | SAE recipe | BSF recipe | SAE | BSF | BSF - SAE | SAE-v2 | BSF - SAE-v2 |", "|" + "---|" * 8]
    tally = {"sae": [], "saev2": []}
    for man in CFG:
        seeds = [s for s in CONFIRM_SEEDS if all(f"{man}|{m}|{s}" in conf for m in ("sae", "bsf", "saev2"))]
        if not seeds:
            continue
        get = lambda m: np.array([conf[f"{man}|{m}|{s}"]["test"] for s in seeds])
        cells = {}
        for base in tally:
            d = get("bsf") - get(base)
            if len(d) < len(CONFIRM_SEEDS):
                cells[base] = f"{d.mean():+.3f} ({len(d)}/5)"
                continue
            clear = abs(d.mean()) > 2 * d.std(ddof=1) and (np.all(d > 0) or np.all(d < 0))
            v = ("win" if d.mean() > 0 else "loss") if clear else "tie"
            tally[base].append(v); cells[base] = f"{d.mean():+.3f} {v}"
        lines.append(f"| {man} | {recipes[man + '|sae']} | {recipes[man + '|bsf']} | {get('sae').mean():.3f} | "
                     f"{get('bsf').mean():.3f} | {cells['sae']} | {get('saev2').mean():.3f} | {cells['saev2']} |")
    for base, v in tally.items():
        lines.append(f"\nBSF vs {base}: {v.count('win')} win / {v.count('tie')} tie / {v.count('loss')} loss "
                     f"(goal: at least 5 wins of 8)")
    text = "\n".join(lines)
    (OUT / "stage10_report.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
