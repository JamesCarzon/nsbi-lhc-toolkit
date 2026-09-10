# Gaussian mixture example -- spike-and-slab variant

Sibling of [`../gaussian_mixture/`](../gaussian_mixture/), built to fix a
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
[README](../gaussian_mixture/README.md) and
[KNOWN_ISSUES.md](../gaussian_mixture/KNOWN_ISSUES.md) for that shared
background (toolkit-level fixes documented there -- pool-depletion in
`throw_toy`, the K-normalization bug, the `nu_pull` reparametrization --
all apply here too, inherited via the same `nsbi_common_utils` toolkit).

## Current focus: histogram (binned) model only

NSBI is explicitly out of scope for now. The histogram model needs no
trained density-ratio models at all -- it's built directly from simulated
event histograms via `WorkspaceBuilder`'s binned NormPlusShape morphing.
Run order for the binned-only path (see `run_binned_pipeline.sh`):

```
simulate_gmm.py                       # analytic sampling -> ROOT ntuples (pos/neg, nominal + nu up/dn)
toy_study.py --models hist            # pseudo-experiments at a grid of true (mu, nu), histogram only
train_quantile_regression.py          # QR calibration of LRS/FTS critical values (default: --model hist)
perform_construction_study.py         # coverage/interval-length study (default: --model hist)
```

`parameter_fitting.py` is skipped for now -- it always builds both hist and
NSBI workspaces in one script and would fail without trained NSBI ratios;
it would need a `--model`-style flag (matching
`train_quantile_regression.py`/`perform_construction_study.py`) to support
a histogram-only mode.

The full NSBI path (`neural_likelihood_ratio_estimation.py`,
`systematic_uncertainty_training.py`, `data_nn_eval.py`,
`validate_nre_against_analytic.py`, then `--model nsbi` on the QR/
construction-study scripts) is unchanged in principle from the parent
example's run order, but hasn't been run under this geometry yet.

## Status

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