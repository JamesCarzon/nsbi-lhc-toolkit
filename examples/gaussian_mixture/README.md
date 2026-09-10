# Gaussian mixture example

A full NSBI pipeline example built around a *known, analytic* likelihood --
see [`model.tex`](./model.tex) for the closed-form density. It's a 2D,
2-component Gaussian mixture:

```
p(x; mu, nu) propto (mu/100) * N(x; [cos(nu), sin(nu)], 0.7^2 I2)
                   +           N(x; [-cos(nu), -sin(nu)], 0.7^2 I2)
```

with POI `mu in [0, 10]` (mixture weight) and nuisance `nu in [0, pi/2]`
(rotates both component means), K=1000 fixed events per "observed" dataset.

See [`KNOWN_ISSUES.md`](./KNOWN_ISSUES.md) for numerical pitfalls found (and
fixed) while building this example -- worth reading before changing the
`nu` systematic's templating or the histogram binning.

This example follows the `../FAIR_universe_Higgs_tautau/` pipeline pattern
closely: it trains neural density-ratio estimators (NRE) and builds both a
binned-histogram and an unbinned-NSBI workspace from them, rather than
fitting the closed-form likelihood directly. The point of using an analytic
model as the "simulator" is that the trained ratios can be validated
directly against ground truth -- something the Higgs example can't do (see
`validate_nre_against_analytic.py`).

See the approved scaffolding plan (in this session's plan file) for the full
Higgs->GMM concept mapping and design rationale; the summary below is the
practical run order.

## Run order

```
simulate_gmm.py                       # analytic sampling -> ROOT ntuples (pos/neg, nominal + nu up/dn)
neural_likelihood_ratio_estimation.py # train p_pos(x)/p_neg(x) at nu0
systematic_uncertainty_training.py    # train p(x; nu_shift)/p(x; nu0) per sample/direction
data_nn_eval.py                       # evaluate trained ratios on the (nominal) Asimov dataset
parameter_fitting.py                  # sanity check: fit + NLL scan, histogram vs NSBI
validate_nre_against_analytic.py      # recommended checkpoint -- compare trained ratios to ground truth
toy_study.py                          # pseudo-experiments at a grid of true (mu, nu)
train_quantile_regression.py          # QR calibration of LRS/FTS_narrow/FTS_wide critical values
perform_construction_study.py         # coverage/interval-length study using the trained QR models
```

All scripts read `config.pipeline.yaml` by default (`--config` to override).
`config_fit_nsbi.yml` / `config_fit_histogram.yml` are the two
`WorkspaceBuilder` configs (unbinned NSBI and binned baseline respectively).

Run `validate_nre_against_analytic.py` before investing time in the
toy/QR/construction stages -- it directly checks whether the NormPlusShape
`nu` interpolation (templated close to nu0, at `nu0 +- pi/16`, see
`config_fit_nsbi.yml`) is trustworthy across the range those later stages
will scan.

Both the histogram and NSBI models now correctly recover `mu` across the
full `toy_study.py` grid (verified in `KNOWN_ISSUES.md`) -- an earlier,
now-fixed bug in `sbi_parametric_model.throw_toy` (depleting its own MC pool
across repeated toys on the same model instance) had made NSBI's `mu`
inference unreliable away from the nominal point; that's resolved.
`toy_study.py`/`parameter_fitting.py` still apply Minuit bounds to the NSBI
fits/scans only (`NSBI_BOUNDS`, never the histogram model), since an
unbounded fit can still occasionally wander at boundary grid points -- see
`KNOWN_ISSUES.md` for why.

## What's scaffolding vs. what needs attention

Most of the script logic (resumable CSVs, joblib parallelism, `_construct_ci`,
plotting helpers, the `inference`/`WorkspaceBuilder`/`sbi_parametric_model`
machinery) is copied verbatim from the Higgs example -- it's model-agnostic.
What's specific to this model and still worth reviewing/tuning:

- **NN training hyperparameters** in `config.pipeline.yaml`'s
  `neural_likelihood_ratio_estimation`/`systematic_uncertainty` blocks --
  a much smaller network than Higgs's (2D problem). Validated as already
  at the Bayes-optimal floor for the "pos" ratio (the hardest one) via a
  direct analytic comparison -- see `KNOWN_ISSUES.md` -- so don't chase
  more capacity/epochs here without re-deriving that floor first.
- **Toy/sample counts** (`toy_study.n_toys`, `train_quantile_regression.n_samples`,
  `construction_study.n_toys`) -- conservative starting values, meant to be
  scaled up once the pipeline runs end-to-end.
- **Histogram binning** (`config_fit_histogram.yml`'s `Binning` list) -- a
  first guess based on the analytic component separation at nu0; refine
  once real simulated data is on hand.
- **Focus functions**: currently just the two from `model.tex`
  (`FTS_narrow`, `FTS_wide`), structured as an extensible list in
  `config.pipeline.yaml`'s `test_statistics.statistics` blocks -- more can
  be added there without touching any script.
