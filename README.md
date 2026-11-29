# LLM_Project_Iqrar
Beyond Linear Directions: Discovering and Steering Concept Manifolds in LLMs

Iqrar Ahmad, 2026EEZ8329, IIT Delhi

Question: can block-sparse featurizers (BSF) find and steer curved concept shapes in
Llama-3.1-8B (layer 19) better than a TopK sparse autoencoder (SAE), if both get the same
budget and the same tuning?

Short answer: BSF beats linear PCA on the curved sets, but it does not beat the SAE on
reconstruction. Its advantage in patching/steering mostly goes away when both methods
make the edit in the same way.

## What is in this folder

| File / folder | Contents |
|---|---|
| `Report.pdf` | Final report (9 pages) |
| `Presentation.pdf` | Presentation slides (25 slides) |
| `paper_acl/` | LaTeX source of the report, compile `main.tex` with pdfLaTeX |
| `slides_source/` | LaTeX source of the slides, compile `main.tex` with XeLaTeX |
| everything else | Code and saved results (see below) |

To regenerate the report's figures and causal table from the saved results (this
overwrites the files in `paper_acl/figures/` and `paper_acl/tables/`):

    python paper_acl/make_figures.py
    python paper_acl/make_tables.py

## How to run

Needs Python 3.10 to 3.13. No GPU needed. Run these inside this folder.

Windows:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Linux / Mac:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Then:

    python show_results.py     # main tables from the saved runs, a few seconds
    python run_demo.py         # trains PCA, BSF and SAE on Days and Years, about 2-3 min on CPU
    python -m pytest tests -q  # sanity checks, a few seconds

`run_demo.py` also accepts `--manifolds days years age temperature` and `--seed`.
CPU numbers can differ a little from the saved GPU numbers.

## Folders

    concept_manifolds/    BSF model and steering helper
    saes.py               TopK SAE
    data.py               prompt sets and activation extraction
    experiments/          one script per experiment stage
    experiments/final_results/   saved outputs of all stages
    tests/
    cache/                Llama activations for all 8 concept sets
    EXPERIMENT_PROTOCOL.md       rules fixed before running the stages
    REPRODUCE.md          commands to rerun every stage

## Experiment scripts

| Script | What it does |
|---|---|
| stage1_curved.py | PCA, kernel PCA, dense autoencoder, BSF |
| stage2_sae.py | TopK SAE with the same tuning |
| stage3_geometry.py, stage3_refit.py, stage3c_dense.py | compactness with fixed units |
| tuning_curves.py, tuning_coords.py | what single units and blocks encode |
| stage5_steering.py, stage5b_causal.py | patching and steering |
| diag_*.py, geometry_analysis.py | why BSF failed on Days |
| stage7_synthetic.py | synthetic shapes with known geometry |
| stage8_variants.py | local and adaptive BSF |
| stage9_context.py | unseen sentence contexts |
| stage10_*.py, stage11_*.py | better encoders, active budget |
| stage12_projection.py, stage13_steer_projection.py | same edit for every method |

Example of rerunning a stage:

    python experiments/stage1_curved.py --manifolds days --seeds 42 --out outputs/check.json

## Reproducing everything

See [REPRODUCE.md](REPRODUCE.md) for the command behind each saved result. Retraining
works with the included activations. Patching and steering also need a GPU, access to
the gated model `meta-llama/Llama-3.1-8B`, and `requirements-full.txt`.

## Credit

The starting point is the public code of "Do Sparse Autoencoders Capture Concept
Manifolds?" (Bhalla et al., 2026, arXiv:2604.28119),
https://github.com/goodfire-ai/sae-manifold, MIT license (see LICENSE).
`data.py` and `saes.py` come from that repository, with some changes. The BSF code, the
experiment scripts, the tests and the results were added for this project.
The slide layout is based on a public-domain Beamer template (see slides_source/LICENCE).
The report uses the ACL style files.
