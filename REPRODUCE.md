# Reproducing the results

Run all commands from the project folder, after the setup in README.md.

New runs are written to `outputs/` or `cache/`. The saved results in
`experiments/final_results/` are not overwritten, so you can compare against them.
(`paper_acl/make_figures.py` and `make_tables.py` rewrite the report's figures and table
from the saved results.)

Most stage scripts skip anything already in their output file. Use a new file name to
force a fresh run.

## What you need

| Level | Needs | Covers |
|---|---|---|
| Check | CPU | `show_results.py`, `run_demo.py`, tests, report figures and table |
| Retrain | CPU or GPU | stages 1-3, 6-11, diagnostics. All 8 activation sets are in `cache/` |
| Causal | GPU (about 11 GB used for this project) and access to Llama-3.1-8B | stages 5, 5b, 12, 13 |

The full runs were made on an NVIDIA RTX 2080 Ti with torch 2.7.1 (CUDA 12.6),
Python 3.12. Running every stage on all sets and seeds takes many hours; to check one
number, limit it with `--manifolds` / `--tasks` and `--seeds`.

For an NVIDIA GPU on Windows, install the CUDA build of torch first:

    pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126

Retrained numbers can differ slightly from the saved ones, especially on CPU or a
different GPU or library version.

Some scripts are slow: `diag_capture.py` took about 20 minutes and `diag_pcainit.py`
takes longer than 15. Llama-3.1-8B does not fully fit in 11 GB, so part of it is moved to
the CPU and the patching/steering scripts are slow too (stage 5 with one seed took about
14 minutes while other work was running).

## One quick check of a single number

    python experiments/stage1_curved.py --manifolds days --seeds 42 --out outputs/check.json

Compare with the entries `days|pca|42` and `days|bsf|42` in
`experiments/final_results/stage1.json`.

## Retraining stages

`SEEDS5` below means `--seeds 42 7 123 0 1`.

| Stage | Command | Saved result |
|---|---|---|
| 1 | `python experiments/stage1_curved.py SEEDS5 --out outputs/stage1.json` | stage1.json |
| 1 grid check | `python experiments/stage1_robust.py --out outputs/stage1_robust.json` | stage1_robust.json |
| 2 | `python experiments/stage2_sae.py SEEDS5 --out outputs/stage2_sae.json` | stage2_sae.json |
| 3 | `python experiments/stage3_geometry.py SEEDS5 --out outputs/stage3.json` | stage3.json |
| 3b | `python experiments/stage3_refit.py --manifolds years days colors geography age formality sent_length temperature SEEDS5 --out outputs/stage3_refit.json` | stage3_refit.json |
| 3c | `python experiments/stage3c_dense.py` | stage3c_dense.json |
| 6 (BSF) | `python experiments/stage1_curved.py --methods bsf2 SEEDS5 --out outputs/stage6_bsf2.json` | stage6_bsf2.json |
| 6 (SAE) | `python experiments/stage2_sae.py --v2 SEEDS5 --out outputs/stage6_sae2.json` | stage6_sae2.json |
| diagnostics | `python experiments/diag_capture.py` (also `diag_width.py`, `diag_pcainit.py`, `geometry_analysis.py`) | diag_*.json, geometry.json |
| unit plots | `python experiments/tuning_curves.py` and `python experiments/tuning_coords.py` | tuning_*.json |
| 7 | `python experiments/stage7_synthetic.py --out cache/stage7/all.json` | stage7_synthetic.json |
| 8 | `python experiments/stage8_variants.py --out cache/stage8/all.json` | stage8_variants.json |
| 7, 8 tables | `python experiments/stage78_report.py` | stage78_report.md |
| 9 | `python experiments/stage9_context.py --out outputs/stage9.json` | stage9_context.json |
| 10 screen | `python experiments/stage10_encoders.py screen --out cache/stage10/screen/all.json` | stage10_screen.json |
| 10 confirm | `python experiments/stage10_encoders.py confirm --out cache/stage10/confirm/all.json` | stage10_confirm.json |
| 10 table | `python experiments/stage10_report.py` | stage10_report.md |
| 11 | `python experiments/stage11_budget_explore.py --out cache/stage11/all.json` | stage11_budget.json |
| 11 table | `python experiments/stage11_report.py` | stage11_report.md |

Stage 10 confirm needs the screening results for all 8 sets, so run the screen step
completely first (without `--manifolds`). The two table scripts for stages 10 and 11
need their run steps first.

## Patching and steering (needs Llama-3.1-8B)

Request access to `meta-llama/Llama-3.1-8B` on Hugging Face, then:

    pip install -r requirements-full.txt
    huggingface-cli login

| Stage | Command | Saved result |
|---|---|---|
| 5 | `python experiments/stage5_steering.py` | stage5_steering.json |
| 5b | `python experiments/stage5b_causal.py SEEDS5` | stage5b_causal.json |
| 5b, PCA init | `python experiments/stage5b_causal.py --v2 SEEDS5 --out outputs/stage5b_causal_v2.json` | stage5b_causal_v2.json |
| 12 | `python experiments/stage12_projection.py` | stage12_projection.json |
| 13 | `python experiments/stage13_steer_projection.py` | stage13_steer_projection.json |

Stages 12 and 13 reuse the saved stage 5b results.

## Extracting activations again (optional)

The files in `cache/` are the ones used for the results. To rebuild one, move it out of
`cache/` and run `python data.py --manifold days` (needs the Llama access above).
The five-template temperature file is rebuilt with
`python extract_temperature_templates.py --rebuild`.
