# Gaussian location-scale example

The simplest possible construction-study example in this repo: `n` iid
observations `X_1..X_n ~ N(mu, sigma^2)`, with `mu` (POI) in `[0, 5)` and
`sigma` (NP) in `(1, 3)`.

Unlike every other example here, the profile likelihood is closed-form: for
a fixed candidate `mu`, the profile MLE of `sigma` is exactly
`sigma_hat(mu) = sqrt(mean((x_i - mu)^2))`, so there's no Minuit/JAX/NSBI
pipeline at all -- see [`gaussian_location_model.py`](gaussian_location_model.py)
for the closed-form profiled `-2*logL(mu)` and the LRS/FTS test-statistic
construction (mirroring `nsbi_common_utils.inference.inference._to_test_statistic`,
reimplemented as a plain numpy function). Everything is vectorized across
toys directly in numpy, with no per-toy loop or joblib parallelism needed.

Toys use `n = 20` observations each -- a deliberately small-N regime, so
finite-sample (non-asymptotic) coverage/length behavior is visible across
the `(mu, sigma)` grid.

## Running

```
python train_quantile_regression.py --config config.yaml
python perform_construction_study.py --config config.yaml
```

The first step calibrates a CatBoost quantile-regression model per named
statistic (LRS + a small focus-function grid over `nsbi_common_utils.trunct`
truncated-Student-t focuses), predicting each statistic's (1-sigma,
2-sigma) critical value as a function of `(mu, sigma_hat(mu))` -- the
*observable* restricted MLE of sigma, not the unknown true sigma, exactly
mirroring how the Higgs example calibrates against the restricted MLE of
TES rather than its true value.

The second step throws many toys across a grid of true `(mu, sigma)`
points (`sigma` fixed at a few representative values, `mu` swept finely,
mirroring how TES was handled in the Higgs construction study), builds
confidence intervals from the calibrated critical values, and saves a
summary CSV plus coverage/length boxplots under `output/`.

LRS's profile likelihood ratio is asymptotically pivotal for this model, so
its coverage should track the nominal level closely across the whole grid
even at `n=20` -- a useful built-in sanity check before trusting the FTS
variants' results.
