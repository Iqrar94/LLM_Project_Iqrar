# Experiment protocol (pre-registered gates)

Written before Stage 1 results. Thresholds below are fixed in advance so they
cannot drift toward whatever the numbers happen to show.

## Rules that apply to every stage

1. **One metric.** Held-out FVE = `1 - sum||x - x_hat||^2 / sum||x - mean_trainsub||^2`,
   computed by `experiments/common.fve`. Every method uses this function. No method
   may centre on anything else (this was the original BSF bug).
2. **Equal tuning.** Each method gets exactly 4 hyper-parameter configurations
   (methods with fewer free knobs get 1 and are noted). Configs are selected on a
   validation slice (15% of train rows), then the selected model is scored once on test.
   Test rows never influence selection.
3. **Equal budget.** All methods use the same number of *active* dimensions `k`
   per manifold (k = 8; k = 9 for colors and geography).
4. **Paired seeds.** Same split seeds for all methods; report paired per-seed differences.
5. **Sanity tests run first** (`tests/test_experiment_metrics.py`): mean-predictor scores 0,
   identity scores 1, PCA-k matches an independent SVD.
6. **Wall clock.** Stage 1 uses 3 seeds (42, 7, 123); only a stage that passes its gate
   is rerun with 5 seeds (0, 1, 7, 42, 123) for the final table.
7. **Red line = stop and fix.** If a gate's red-line condition triggers, no later stage
   runs until the cause is found (bug, tuning imbalance, or a real negative result that
   changes the claim).

## Stage 1 - curved manifolds: BSF vs linear PCA vs non-linear PCA

Methods (all k active dims): linear PCA; kernel PCA (RBF + ridge pre-image);
dense non-linear autoencoder with a k-dim bottleneck (MLP); Grassmannian BSF.

Curved set: years, days, colors, geography.

| Gate | Condition |
|---|---|
| G1a PASS | BSF - PCA >= +0.02 on every seed, on >= 3 of the 4 curved manifolds |
| G1a RED LINE | BSF - PCA < -0.02 on any curved manifold on the mean over seeds |
| G1b (informational) | compare BSF with the better of kernel PCA / AE per manifold. If a dense non-linear method beats BSF by > 0.05 on a majority of manifolds, the claim "sparse blocks are needed" is not supported on reconstruction alone, and Stage 3 (compact / interpretable structure) carries the argument. |

## Stage 2 - BSF vs TopK SAE (equal tuning)

SAE gets the same 4-config budget (lr x steps). Gate: paired BSF - SAE per manifold.
Report as win / tie (within 2 paired SD) / loss. No "win" claim unless a paired
difference exceeds 2 paired SD on a majority of manifolds.

## Stage 3 - compactness and interpretability of the geometry

Fixed train-selected support capture (`capture_curves`), receptive-field organisation
(`compute_tiling_organization`), coordinate readout from single active blocks,
and intrinsic dimension of the hard manifolds (formality, sent_length).

## Stage 6 - PCA-plane initialisation (pre-registered before running; added after the causal diagnostics)

Motivation (diagnostics `diag_capture.py`, `diag_width.py`, `diag_pcainit.py`): on Days the BSF dictionary captured only
0.68 of the class-mean direction at budget 8 versus 0.89 for the SAE and 0.98 for PCA; widening the dictionary did not
help; initialising frames from consecutive principal-component pairs raised capture to 0.95 and held-out FVE by about
0.02 in all 5 seeds. **Forking-path caveat:** the idea was found by looking at Days (which is also an evaluation
manifold), so Days is not a held-out test of it; the other manifolds are.

Rules (same as Stages 1-2): one metric (`common.fve`), at most 4 configs per method chosen on validation, test scored once,
paired seeds (0, 1, 7, 42, 123), verdict = mean paired difference > 2 paired SD with the same sign in every seed.
- BSF-v2 grid (4 configs): init in {data, pca} x lr in {1e-3, 3e-3}  (the `random` init is replaced by `pca`).
- SAE-v2 grid (4 configs): init in {random, pca} x (lr, steps) in {(5e-4, 4000), (2e-3, 4000)}; `pca` = decoder
  columns initialised to the top principal directions of the training rows (encoder = decoder^T), remaining columns random.
  This gives the SAE the same PCA information, so the comparison stays like for like.
- Reported comparisons: BSF-v2 vs SAE-v2 (primary), BSF-v2 vs original SAE, original BSF vs SAE-v2, on all 8 manifolds.
- Follow-ups only if Stage 6 shows a gain: refit compactness (Stage 3b rule) and the Days/Colors causal test, again with
  both methods using their v2 models. Results are reported whether or not BSF-v2 wins; the original Stage 1-5 numbers stay
  in the record.

## Stage 7 - synthetic manifolds (pre-registered before running)

Question: under which controlled conditions does a global, local or adaptive BSF beat a TopK SAE?

- **Data.** Ambient d = 128. Shapes: disk (flat control, linear dim 2), circle (2), sphere (3), torus (4),
  harmonic curves with 4 harmonics and amplitude decay a in {0.5, 1.0} (linear dim 8; larger a = more curved).
  Each shape sits in a random orthonormal subspace, signal scaled to mean squared norm 1 per manifold.
  Isotropic noise with total power 0.01 or 0.1 times one manifold's signal power.
  Regimes: `single` (one manifold, k = 4) and `super` (16 manifolds of the same shape, 2 active per sample, k = 8).
  4000 train / 500 val / 1000 test points.
- **Methods.** PCA(k); TopK SAE (64 atoms); global Grassmannian BSF (32 blocks, b = 2); local BSF = affine
  Grassmannian (same, plus one centre per block); adaptive BSF (16 blocks of size 1, 8 of size 2, 8 of size 4 = 64
  atoms, each sample greedily spends k active dims on blocks ranked by squared norm / size^alpha).
- **Equal tuning.** 4 configs each, chosen on val. SAE: init {random, pca} x lr {1e-3, 3e-3}. Global and local:
  init {data, pca} x lr {1e-3, 3e-3}. Adaptive: init {data, pca} x alpha {0.5, 1.0}, lr 3e-3.
  **Every dictionary method gets the same steps (2000) and batch size (128).**
- **Disclosed asymmetry.** Local BSF centres add a decoder offset per active block that is not counted in k.
- **Metrics.** Primary: test FVE against the noisy test data. Secondary: FVE against the clean signal; oracle
  subspace recovery (share of a planted subspace spanned by the best units using no more atoms than its linear dim,
  rounded up to whole blocks).
- **Verdict.** Per condition, variant minus SAE: win/loss if |mean paired diff| > 2 paired SD with the same sign in
  all 5 seeds (0, 1, 7, 42, 123); otherwise tie.
- **Predictions, stated in advance.** P1: global BSF does not lose to the SAE when the shape's linear dim is <= b.
  P2: its margin over the SAE falls when linear dim exceeds b. P3: in `super` with linear dim = b (disk, circle) it
  beats the SAE. P4: adaptive BSF is not worse than global BSF when linear dim differs from b.

## Stage 8 - local and adaptive BSF on the eight real manifolds (pre-registered before running)

- Same splits, metric, k and seeds as Stages 1-2. Dictionary atoms as in CFG (G*b, min 16 for the SAE).
- Global, local, adaptive BSF with the grids of Stage 7, **4000 steps, batch 32**, matching SAE-v2 (Stage 6),
  whose stored results are the comparator. Adaptive BSF splits the G*b atoms into sizes 1, 2, 4 (about 1/4, 1/4, 1/2).
- Report every manifold and every variant, win or lose. No variant is picked per manifold after seeing test scores.
- These test sets have been scored in earlier stages, so Stage 8 is exploratory, not a fresh confirmation.

## Stage 9 - is concept geometry stable across contexts? (pre-registered before running)

First step of the context-invariance direction. Uses only data that already carry a context label, fully crossed
with the concept: Temperature (5 templates x the same 150 Fahrenheit values) and Days (7 days x 8 time phrases).
Layer 19, last token, as before. No new prompts or model calls.

**9a geometry (no training).**
- Two-way variance decomposition of the activations into context main effect, concept main effect and
  concept x context interaction. *Concept invariance* = concept main effect / (concept main + interaction).
- Per context, the concept subspace = top-m PCs of that context's rows after removing the context mean
  (m = 3 Temperature, m = 4 Days). Pairwise subspace similarity = mean squared cosine of the principal angles.
- Participation ratio per context.

**9b leave-one-context-out.** For each held-out context: train on the other contexts (15% of those rows as
validation for config choice), test once on the held-out context. Methods: PCA(k); SAE-v2 grid; global BSF grid
(Stage 7/8 code, 4000 steps, batch 32, same atoms and k as CFG). Seeds 42, 7, 123 (model init; folds are fixed).
Metrics on the held-out context:
1. adaptive FVE (the model's own encoding);
2. fixed-support FVE (units chosen on train by `greedy_refit`, LS readout fitted on train, applied to test);
3. concept readout transfer (ridge trained on train-context codes; Temperature: Fahrenheit; Days: cos and sin of
   the day angle, R^2 averaged);
4. activation stability: Jaccard overlap between a held-out row's active units and those of training rows with
   the same concept value (SAE features, BSF blocks).
Also reported: the gap between validation FVE (seen contexts) and held-out-context FVE.

**Verdicts.** BSF vs SAE on each metric, over held-out contexts x seeds, paired by (context, seed): win/loss if
|mean diff| > 2 SD of the per-context means and the sign holds in every held-out context; otherwise tie.

**Prediction test.** Spearman correlation, per dataset, between a held-out context's mean subspace similarity to
the other contexts and each method's FVE gap. n = 5 and 8, so only large effects are detectable.

**Limits stated in advance.** Two concepts. Days test folds have 7 rows. Templates are few, so "unseen context" is a
narrow test. New multi-template prompts for more concepts are a later stage that needs model calls.

## Stage 10 - encoder improvements: can BSF beat the SAE on a majority of manifolds? (pre-registered before running)

Goal stated openly: BSF wins against the SAE on at least 5 of 8 real manifolds (test FVE). It may not be reached.

- **Hypotheses.** (E1) BSF's tied encoder is weaker than the SAE's free encoder. (E2) Block top-k by norm picks
  overlapping blocks whose contributions double count; a block matching-pursuit encoder (select, subtract, repeat)
  avoids this.
- **Symmetry rule.** One model class for both. SAE = block size 1, non-negative codes, top-k units. BSF = CFG block
  size, signed codes, orthonormal frames, CFG l0 blocks. Same atoms, same active dimensions k. Each method gets the
  same 2 x 2 recipes (encoder tied | untied) x (inference topk | pursuit) and the same configs
  (init data | pca) x (lr 1e-3 | 3e-3).
- **Screening (development).** Seeds 42, 7, 123 splits; 2000 steps, batch 32; **validation FVE only, test rows are
  never scored.** Per method and manifold, the recipe with the highest mean validation FVE (best config per seed) is
  frozen.
- **Confirmation (run once).** New split seeds 11, 23, 57, 101, 202; frozen recipe; 4 configs selected on validation;
  4000 steps; test scored once. Verdict: mean paired BSF - SAE > 2 paired SD with the same sign in all 5 seeds.
  Secondary comparator: the unchanged SAE-v2 procedure on the same splits.
- **Stop rule.** No change to recipes after confirmation results are seen; no re-run on those splits. The result is
  reported whatever it is.
- **Caveats stated in advance.** New splits re-use the same underlying prompts, so this is not a fresh data set.
  Temperature's test set is the fixed held-out template for every seed. Pursuit costs more compute per sample.

## Stage 11 - active-budget exploration (EXPLORATORY; written after Stage 10 results, before this sweep ran)

- Motivation: BSF won no manifold in Stage 10. Question: does the BSF - SAE gap depend on the active budget?
- Validation FVE only (screening seeds 42, 7, 123); test rows are never available. Active blocks l0 in {1, 2, 6} plus the
  base value from Stage 10 screening; k = l0 x block size for both methods; same atoms, configs, 2000 steps, and each
  method's Stage 10 recipe. Every budget and manifold is reported.
- No claim can rest on this sweep. A budget where BSF leads becomes a hypothesis that must be fixed here and confirmed
  once on data not used before (new prompts or new concepts) before it is reported as a result.

## Stage 12 - projection-edit control for the causal comparison (written before running)

- Motivation: the Stage 5b patch writes codes. For BSF and PCA this equals an orthogonal projection of (clean - corrupt)
  onto the support; for the SAE it passes through the encoder. The SAE gap could be an artefact of the edit.
- Patch every stored Stage 5b support (original and Stage 6 models, refit and causal, Days and Colors, 5 seeds) with
  both the stored code edit (reproduction check) and P_S(clean - corrupt). Supports are not reselected.
- Verdict: same paired rule as before (mean difference > 2 paired SD, same sign in all seeds), BSF - SAE under the
  projection edit. If a BSF win under the code edit is not a win under the projection edit, the paper must say the
  advantage depends on the edit. Reported whatever the outcome.

## Stage 13 - projection-edit control for steering (written before running; after the Colors rows of Stage 12 were seen)

- Motivation: Stage 12 showed that part of the SAE's patching gap comes from the code edit. The steering "shift" edit has
  the same asymmetry: for BSF and PCA it equals P_S(mean_t - mean_s); for the SAE it is relu(z + delta) - z.
- Every stored Stage 5b support (original and Stage 6 models, refit and causal, Days and Colors, 5 seeds) is steered on
  the same eval prompts with the stored shift edit (reproduction check) and with P_S(mean_t - mean_s), where mean_c is the
  mean training activation of class c. Supports are not reselected. Hit = top-1 among answer tokens equals target answer.
- Verdict: same paired rule, BSF - SAE under the projection edit. Reported whatever the outcome.

Correction to the Stage 12 and 13 motivation (added after both ran): the BSF code edit equals a projection onto the
support only if the selected blocks are mutually orthogonal; in practice the two edits give close but not identical
scores. PCA is exact.
