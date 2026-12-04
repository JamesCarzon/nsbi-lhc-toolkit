# Gaussian mixture example -- spike-and-slab variant

Sibling of [`../../examples_archive/gaussian_mixture/`](../../examples_archive/gaussian_mixture/), built to fix a
boundary-driven coverage miscalibration found there (1-sigma coverage
over-covered at `mu=0`, under-covered at `mu=0.3-0.6`, recovering by
`mu=0.9` -- the textbook Self-Liang/Chernoff phenomenon for a
likelihood-ratio statistic with a parameter pinned at a hard physical
boundary). See [`KNOWN_ISSUES.md`](./KNOWN_ISSUES.md) for the full
derivation and fix.

The model ([`model.tex`](./model.tex)) differs from the parent example in
geometry -- signal ("pos") and background ("neg") have DIFFERENT means and
DIFFERENT (anisotropic) covariances; only background's mean depends on the
nuisance `nu` (an additive shift, not a rotation):

```
p(x; mu, nu) propto (mu/20) * N(x; [1,1], diag(1,1))
                   +          N(x; [2+nu,0], diag(5,9))
```

At `mu=1, nu=0`: 50 signal events, 1000 background events. This keeps the
signal/background density ratio globally bounded (signal's covariance is
smaller than background's in both axes), which is what makes it safe to
extend `mu`'s fit/calibration domain below its physical floor of 0
(`priors.mu`/`scan_range` use `[-1, 10]`, not `[0, 10]`) to smooth the
boundary distortion -- reported confidence intervals are still floored back
to the physical `[0, 10]` range (`MU_FLOOR` in
`perform_construction_study.py`), matching the Higgs example's own
precedent for `mu_htautau`. `nu`'s scanned/prior range is `[-1, 1]`,
comfortably inside the verified-safe `[-3.87, 1.87]` window -- see
`KNOWN_ISSUES.md` for the derivation.

Everything else -- the NSBI/histogram `WorkspaceBuilder` machinery, the
`nu`/`nu_pull` NormPlusShape systematic setup (names kept as-is despite the
new additive-shift meaning), resumable CSVs, QR calibration, joblib
sharding patterns -- is unchanged from the parent example; see its
[README](../../examples_archive/gaussian_mixture/README.md) and
[KNOWN_ISSUES.md](../../examples_archive/gaussian_mixture/KNOWN_ISSUES.md) for that shared
background (toolkit-level fixes documented there -- pool-depletion in
`throw_toy`, the K-normalization bug, the `nu_pull` reparametrization --
all apply here too, inherited via the same `nsbi_common_utils` toolkit).

## Current focus: histogram (binned) model only

NSBI is explicitly out of scope for now. The histogram model needs no
trained density-ratio models at all -- it's built directly from simulated
event histograms via `WorkspaceBuilder`'s binned NormPlusShape morphing.
Run order for the binned-only path (see `run_binned_pipeline.sh`):

```
scripts/simulate_gmm.py                                   # analytic sampling -> ROOT ntuples (pos/neg, nominal + nu up/dn)
scripts/toy_study.py --models hist                        # pseudo-experiments at a grid of true (mu, nu), histogram only
scripts/quantile_regression/train_quantile_regression.py  # QR calibration of LRS/FTS critical values (default: --model hist)
scripts/quantile_regression/run_construction_study.py     # coverage/interval-length study (default: --model hist)
scripts/quantile_regression/study_qr_sample_size_mse.py   # QR accuracy vs. QR training-set size
```

## Script layout

All scripts run from this directory (`python scripts/<...>.py --config config.pipeline.yaml`).

- `scripts/`: the common pipeline (simulation, NRE/systematics training, fits, toys) and the modules
  the studies share (`toy_study.py`, `gmm_analytic.py`).
- `scripts/quantile_regression/`: critical values from quantile regression: QR training, the
  construction study, the QR-training-size study, and shard merging.
- `scripts/asymptotic/`: the same questions answered with asymptotic formulas instead of QR
  (`nsbi_common_utils.asymptotics`, with the exact binned-model Fisher information J_e): Wilks for
  LRS, and for FTS either the wide-focus cutoff C_A (`fts_cutoff`, valid when the focus is much wider
  than the likelihood) or the Gaussian-product cutoff C_B (`fts_cutoff_gaussian_product`, focus
  moment-matched to a Gaussian, valid when the two widths are comparable). Which applies is set by
  rho = J_e var_f, the focus width relative to the likelihood width.
  - `run_sample_size_scaling.py` (wrapping `sample_size_scaling.py`): the cutoff comparison. For yield
    scales k = 1/16 ... 8 and a grid of true (mu, nu), high-statistics MC quantiles of all 17 QR
    statistics against C_A, C_B, the QR trained at the same scale (k = 1, 2, 4) and the k = 1 QR at
    every scale -- both as quantile estimates at the truth (RelMSE vs. the MC quantile) and as
    per-toy plug-in cutoffs (realised coverage), plotted against rho
    (`sample_size_scaling_study` config block; analysis in `nsbi_common_utils.cutoff_comparison`).
    `--scales`/`--results_path` split the toys across hosts; `--analysis_only` redoes the summary
    and figures. The earlier single-focus version is in `scripts/asymptotic/archive/`.
  - `run_construction_study.py` (wrapping `construction_study.py`): the construction study with
    formula cutoffs, paired toy by toy with the QR run (reads the `construction_study` block;
    outputs get an `_asymptotic` suffix). `--approximation product` uses C_B instead of C_A
    (`_asymptotic_product` outputs); `--approximation wide product` computes both from one scan per
    toy. `--approximation asimov` is the Asimov-width cutoff C_S (`asymptotics.fts_cutoffs_asimov`, after
    the "New cutoff" note): the likelihood width is calibrated on the Asimov data at the plug-in
    point instead of taken from the Fisher information. Closed form (eq. (1)) for Gaussian foci,
    exact numerical quantile for the Student-t foci; `_asymptotic_asimov` outputs, about 1-2 s (GMM)
    or 8 s (FAIR) per toy on top of the scan. Supports `--yield_scale` like the QR construction study.
    `run_asymptotic_construction_scales.sh` runs all three approximations at every yield scale of the
    cutoff study (1/16 ... 8).
  - `compare_construction.py`: collects every QR / C_A / C_B / C_S construction summary at every scale into
    `output/construction_study/construction_comparison.csv` and draws coverage and interval length
    vs. true mu (per scale) and vs. scale in `output/plots/construction_comparison/`.
  - `make_core_figures.py`: the core results figures -- the construction study's coverage and
    interval-length boxplots with C_B cutoffs, one directory per sample-size scale, in
    `output/figures/construction_C_B/k{scale}/` (`paired/`: LRS vs. each FTS focus). Reads only the
    C_B construction summaries, so it reruns in seconds.

Superseded runs (every earlier `*_archive_*` output and plot directory) are kept under
`output/archive/`, with their original relative paths.

Anything that fans out over loky workers with a per-worker model cache is launched through its
`run_*.py` wrapper, never as `__main__` (see `scripts/quantile_regression/run_construction_study.py`).

## Differences from FAIR_universe_Higgs_tautau

Same pipeline shape and the same 17 statistics (LRS + 16 FTS focus configs); these differ:

- **QR models**: one single-quantile CatBoost model per (statistic, level) here; one `MultiQuantile`
  model per statistic there (see `KNOWN_ISSUES.md` for why this example split them).
- **Nuisance bounds**: `SCAN_BOUNDS` on `nu_pull` in QR training *and* construction here. FAIR
  applies its TES/JES bounds in construction only, so its QR is trained on unbounded fits.
- **Scan grids**: 201 points on [-1, 5] for both QR training and construction here; FAIR trains QR on
  76 points and constructs on 301.
- **Options only here**: `--model nsbi`, `--yield_scale` for QR training and the QR construction study
  (FAIR has it only in the asymptotic construction study), and construction sharding
  (`--seed`/`--results_path` + `merge_construction_shards.py`).
- **Sample-size study**: here, the full cutoff comparison (C_A, C_B, QR vs. MC, yield scales
  1/16-8, realised coverage). FAIR still has the earlier design (relative scales 1.0-0.1, C_A
  only, QR comparison via `plot_qr_vs_formula_error.py`) and hasn't been rerun since its fixes.

`parameter_fitting.py` is skipped for now -- it always builds both hist and
NSBI workspaces in one script and would fail without trained NSBI ratios;
it would need a `--model`-style flag (matching
`quantile_regression/train_quantile_regression.py`/`perform_construction_study.py`) to support
a histogram-only mode.

The full NSBI path (`neural_likelihood_ratio_estimation.py`,
`systematic_uncertainty_training.py`, `data_nn_eval.py`,
`validate_nre_against_analytic.py`, then `--model nsbi` on the QR/
construction-study scripts) is unchanged in principle from the parent
example's run order, but hasn't been run under this geometry yet.

## Status

**Model settings since 2026-10-08** (earlier results: `output/archive/*_archive_20261008_pre_unconstrained_asimov/`,
see the MANIFEST there). `config_fit_histogram.yml` sets `ConstrainNuisances: false`, so the NLL has
no Gaussian(0, 1) penalty on `nu_pull`. Fits and scans bound nu to `gmm_analytic.NU_FIT_RANGE` =
(-1.5, 1.5), wider than the (-0.5, 0.5) range toys are thrown over. Unconstrained, ±0.5 left 23% of
restricted fits at the true mu on the bound; ±1.5 leaves about 3%. QR evaluated at nu_hat outside its
training range extrapolates flat. The NSBI model keeps its constraint and the ±0.5 bound.

Histogram model verified working end-to-end under the new geometry: Asimov
fit recovers `mu=1.0, nu_pull=0.0` exactly, toy fits track truth across
`mu_true in {0,1,2,3}` with no NaN, and `run_binned_pipeline.sh`'s full
`toy_study`/`train_quantile_regression`/`perform_construction_study` run
completes. See `KNOWN_ISSUES.md` for what was found and fixed along the way
(a toolkit constraint on `Systematics.Samples`, and the histogram binning
`Filter` needed for this geometry's broad background tail).

## TODO

1. I want to construct templates based on x1 and x2 using large scale 
simulations, and i want those templates to be morphed in the standard way that 
histfactory does it, via interpolation.
2. I want the train and scan range reduced to [-1, 5] and scan resolution to be 
increased to 201 -- 101 pts over 
[0, 10] for intervals as small as 0.5 could mean a difference in coverage 
and size reports that's significant.
3. I want a script in the binned analysis pipeline which evaluates QR at a 
log-scale range of train set sizes via MC to report mean squared error.