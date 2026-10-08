# Known issues

This file tracks findings specific to the spike-and-slab redesign. For
toolkit-level fixes inherited unchanged from the parent example (pool
depletion in `throw_toy`, the K-normalization bug, the `nu`/`nu_pull`
Gaussian-constraint reparametrization, the NormPlusShape interpolation NaN
issue, the NSBI Migrad-blowup-at-boundaries fix), see
[`../../examples_archive/gaussian_mixture/KNOWN_ISSUES.md`](../../examples_archive/gaussian_mixture/KNOWN_ISSUES.md)
-- all of it applies here too via the shared `nsbi_common_utils` toolkit.

## Boundary-driven 1-sigma coverage miscalibration (motivating this variant)

**Found by**: `perform_construction_study.py --model nsbi` on the parent
`gaussian_mixture` example (100 toys/grid-point, full 33-point mu x nu
grid). Every test statistic (LRS and all 9 FTS variants) showed the same
pattern:

| mu_true | LRS 1-sigma coverage | target |
|---|---|---|
| 0.0 | 0.927 (over-covered) | 0.6827 |
| 0.3 | 0.557 (under-covered) | 0.6827 |
| 0.6 | 0.553 (under-covered) | 0.6827 |
| 0.9 | 0.659 (recovering) | 0.6827 |

**Root cause**: this is the textbook Self-Liang/Chernoff phenomenon for a
likelihood-ratio statistic with a parameter pinned at a hard physical
boundary (`mu>=0`). Higgs fixes the analogous issue for `mu_htautau` by
extending the QR training prior/scan domain below 0 (`[-1, 5]`) and leaving
Migrad's fit unbounded there -- valid because `B + mu*S` stays a positive
Poisson rate for mildly negative `mu` (signal << background, aggregate
count only).

**Why the parent example can't just copy that fix**: GMM's unbinned NSBI
likelihood needs the *per-event* intensity

```
dnu/dx(x; mu, nu) = mu * nu_pos^tot * ratio_pos(x) + nu_neg^tot * ratio_neg(x)
```

to stay non-negative everywhere, not just the aggregate rate. The parent
example's `pos`/`neg` are two Gaussians with **equal covariance** and
**different means** -- for equal-covariance Gaussians, `ratio_pos(x)/ratio_neg(x)`
is *unbounded* (grows without bound moving toward the pos mean, away from
the neg mean), so no finite negative `mu` keeps `dnu/dx(x)>=0` everywhere:
a signal-only "island" exists arbitrarily far out no matter how negative
`mu`'s floor is set. The safe condition, derived directly:

```
ratio_pos(x)/ratio_neg(x) <= nu_neg^tot / (|mu| * nu_pos^tot)   for every x
```

only yields a genuine finite floor if `max_x[ratio_pos(x)/ratio_neg(x)]` is
finite -- true for a narrow peak on a broad, everywhere-comparable
background (a "bump on a continuum," the standard HEP search setup), false
for the parent example's geometry.

## Fix, v1 (SUPERSEDED): spike-and-slab redesign with matched means

First implementation shared a mean between `pos`/`neg`, differing only in
an isotropic covariance scale (`SIGMA_SIG=0.15` vs `SIGMA_BKG=0.7`), giving
a clean closed form `R_max = (SIGMA_BKG/SIGMA_SIG)^2`. **Replaced** (per
explicit request) by the general geometry below before any NRE training
completed on it -- kept here only as context for why the closed-form
R_max derivation looked different in an earlier version of this file.

## Fix, v2 (current): general mean + anisotropic-covariance geometry

**Design**: signal ("pos") and background ("neg") now have **different**
means AND **different** (diagonal, anisotropic) covariances:

```
signal     = N(mean=(1, 1),   cov=diag(1, 1))          -- FIXED, no nu-dependence
background = N(mean=(2+nu, 0), cov=diag(5, 9))          -- nu shifts the mean along x1 only
at mu=1: 50 signal events, 1000 background events (mu/20 : 1 weight ratio)
```

Unlike v1, `nu` is now an **additive shift** on background's mean
x1-coordinate (nominal `nu=0` -> background mean `(2,0)`), not a rotation,
and signal has **no nuisance dependence at all**.

**Why this still bounds the ratio (without matched means)**: signal's
covariance is smaller than background's in *both* axes (`1<5`, `1<9`). The
log-ratio's quadratic form in `x` has coefficients `-0.5/1+0.5/5=-0.4` (x1)
and `-0.5/1+0.5/9=-0.444` (x2) -- both negative *regardless of `nu`* (nu
only shifts the linear/mean term, not the quadratic curvature) -- so
`R_max(nu) = max_x[p_sig(x)/p_bkg(x;nu)]` is finite for every `nu`, no
matched-mean trick required. General principle: `Sigma_sig` having smaller
eigenvalues than `Sigma_bkg` in every direction is *sufficient* for global
boundedness, regardless of where the means sit.

**Safe range for `mu_min=-1`**: with `nu_pos_tot=50`, `nu_neg_tot=1000` at
`mu=1`, the safe condition is `R_max(nu) <= nu_neg_tot/(1*nu_pos_tot) = 20`.
Computed numerically (scipy 2D maximization + bisection): `R_max(nu)` is
minimized at `nu=-1` (`R_max=7.14`, where background's mean x1 coincides
with signal's mean x1=1) and crosses the safe threshold of 20 at
`nu=-3.87` and `nu=+1.87`. Safe window: **`nu in [-3.87, 1.87]`**. `nu`'s
actual scanned/prior range (`[-1, 1]`, matching the `TES`/`JES`-style
"template width" convention) sits comfortably inside on both sides.

**Naming decision**: kept `nu`/`nu_pull`/`NU0`/`NU_DELTA` names as-is (not
renamed to `r`/`r_pull`) even though the parameter's physical meaning
changed from rotation to additive shift -- only formulas/docstrings
changed. `NU0=0.0`, `NU_DELTA=1.0` (so `pull_from_nu` is the identity map;
templates sit exactly at `nu=+-1`).

**Changes applied**:
- `gmm_analytic.py`: `component_logpdf`/`sample_component` now take a
  `process` string (`'pos'`/`'neg'`) instead of a `sigma`/`sign` scalar,
  since the two components have genuinely different means AND covariances
  (no shared-mean/shared-shape shortcut anymore). Replaced
  `radial_distance` with `log_likelihood_ratio` (see next point).
- **Histogram observable changed again**: v1's `radial_distance` (distance
  from the shared mean -- the sufficient statistic when only covariance
  scale differs) no longer applies once means differ too. Replaced with
  the **exact analytic log-likelihood-ratio**
  `t(x) = log p_pos(x) - log p_neg(x; nu0)`, the Neyman-Pearson-optimal 1D
  discriminant for any two known densities -- the principled general-case
  choice, not a geometry-specific shortcut.
- `simulate_gmm.py`: `POS_RAW_NORM=50.0`, `NEG_RAW_NORM=1000.0` (was
  `K/100`/`K`); samples from the new per-process mean/covariance.
- `model.tex`, `config_fit_nsbi.yml`, `config_fit_histogram.yml`: updated
  to the new formula and `mu/20 : 1` weight convention.
- `config.pipeline.yaml`: `nu`'s priors/grid changed from `[0, pi/2]`-style
  values to `[-1, 1]` throughout (`train_quantile_regression.priors.nu`,
  `toy_study`/`construction_study` grids).

## Toolkit constraint found while wiring up the new Systematics: every
## sample in a region needs a modifier for every declared systematic

**Found by**: removing `pos` from `nu_pull`'s `Samples` list in
`config_fit_histogram.yml`/`config_fit_nsbi.yml` (since `pos`/signal has no
nu-dependence at all in the new geometry, this seemed like the "clean"
choice) -- crashed `sbi_parametric_model._get_systematic_data` with
`TypeError: list indices must be integers or slices, not NoneType`
(`modifier_index` came back `None` for `pos` since it had no declared
modifier for that systematic).

**Root cause**: `WorkspaceBuilder`/`sbi_parametric_model` require every
sample in a region to carry a modifier entry for every systematic declared
in that region -- there's no supported "this systematic doesn't apply to
this sample" exclusion.

**Fix**: keep `pos` listed in `nu_pull`'s `Samples`, `Up`, and `Dn` blocks
(both config files), pointing at the same `dataset_nu_up.root`/
`dataset_nu_dn.root` files as before. This is harmless, not a workaround --
since `pos` has no nu-dependence, `simulate_gmm.py` already samples it
identically regardless of which `nu` is passed, so its "Up"/"Dn" data is
already statistically identical to nominal; the resulting trained/templated
systematic variation for `pos` is just the identity, which is the physically
correct answer for a nu-independent sample.

## Histogram binning: background's tail is too broad for a simple range extension

**Found by**: checking `config_fit_histogram.yml`'s new `t_proj`
(log-likelihood-ratio) binning for empty bins (the same failure mode as the
parent example's first KNOWN_ISSUES.md entry -- an empty bin in one
NormPlusShape variation but not another divides by zero -> NaN NLL),
against 500k simulated events/sample/variation.

**Symptom**: background's covariance is broad (`diag(5,9)`), so its
`t_proj` tail extends extremely far negative (0.1th percentile ~ -50 at
nominal). Naively widening the histogram's lower bin edge to try to capture
that whole tail doesn't work: `pos` (signal) has essentially zero density
below `t_proj ~ -8` (its empirical minimum over 500k draws was -8.47), so
any bin edge placed further negative than that is *permanently* empty for
`pos` regardless of how the rest of the binning is chosen -- 0/0 in the
NormPlusShape ratio is exactly as broken as x/0.

**Fix**: added `Filter: "t_proj > -6"` to the `SR` region in
`config_fit_histogram.yml`, defining the signal region as excluding the
deep background tail entirely -- a legitimate preselection-style cut
(matching how Higgs's own `Filter` field is used to define its regions),
not an accidental data loss. Verified non-empty bins for both `pos` and
`neg` across nominal/`nu_up`/`nu_dn` at this range (`pos` loses <0.01% of
its mass to the cut; `neg`'s SR yield reflects the filter by design, not an
oversight).

## v2 results: coverage still off, and scan resolution isn't the fix

The full `run_binned_pipeline.sh` run under v2 (100k QR samples, 1000 toys
x 11 mu x 3 nu construction study) showed LRS 1-sigma coverage around 0.60
against the 0.6827 target -- flat across `mu` (the boundary-driven
distortion this variant exists to fix is gone), but with a clear
`nu`-dependent degeneracy: best at `nu=0` (nominal), worse the further `nu`
moves from 0 in either direction (0.64 at `nu=0`, 0.57-0.59 at `nu=+-1`,
and on a finer grid, 0.69-0.77 at `nu=0`, 0.56-0.66 at `nu=+-0.5`).
Mechanism: background's mean moves along x1 with `nu`; at `nu=-1` it
coincides with signal's own mean (also where `R_max(nu)` is minimized),
maximizing the mu-nu degeneracy -- confirmed via the interval midpoint,
which is biased +0.44 (mu overestimated) at `nu=-1` and -0.23 (mu
underestimated) at `nu=+1`.

**Scan resolution (101 vs 201) does not fix this.** Reproduced the exact
same toys at a specific low-coverage point (`mu=0.3, nu=-1`, 300 toys) and
across a 12-point grid in the central region (`mu in {0.3,0.6,0.9,1.2}`,
`nu in {-0.5,0,0.5}`, 200 toys each). Finer resolution gives a small,
*consistent* (12/12 points improved) but *insufficient* +0.02-0.05 coverage
boost -- confirms `train_quantile_regression.py`'s own code comment that
CatBoost's QR predictions already generalize continuously past the
training grid's resolution. Applied anyway (`scan_size: 101 -> 201`,
config-wide) since it's a real, free improvement, but the `nu`-driven
degeneracy is the actual remaining problem.

## Fix, v3 (current): revert to a genuinely 1D model

Per explicit instruction, rather than building genuine 2D `(x1,x2)`
HistFactory-style templates (the toolkit has no native multi-dimensional
binning -- confirmed by checking `workspace_builder.py`/
`schemas/config.json`, where `Region.Variable` is a single string and
`Binning` one flat edge list) to address the mu-nu degeneracy, **dropped
the second dimension entirely** and moved to new, broader 1D scale
parameters:

```
signal (pos)     = N(mean=1,    std=1)      -- fixed, no nu-dependence
background (neg) = N(mean=2+nu, std=5)      -- nu shifts the mean (additive)
at mu=1: 50 signal, 1000 background (mu/20 : 1, unchanged from v2)
```

Single scalar observable `x1` (dropped `x2` and the `log_likelihood_ratio`/
`t_proj` derived observable v2 needed) -- bin directly on `x1`, which is
already the full/sufficient statistic for a 1D observable.

**Boundedness/safe range re-derived for the new numbers**: signal's
variance (1) vs. background's (25) is an even larger disparity than v2's
per-axis `1<5`/`1<9`, so `R_max(nu)` is smaller and the safe window much
wider: minimized at `nu=-1` (`R_max=5.0`, means coincide) and stays under
the safe threshold of 20 all the way to **`nu in [-9.16, 7.16]`** (vs. v2's
`[-3.87,1.87]`). `nu`'s scanned/prior/template range was also narrowed to
**`(-0.5, 0.5)`** (was `(-1,1)`), so `NU_DELTA=0.5` (was `1.0`) --
comfortably inside the safe window either way.

**Histogram binning re-derived for the new distribution**: background's
std=5 still gives a much broader tail than signal (signal's density is
effectively zero past `|x1|~6-8`), so the same "any bin edge past where
signal has support is permanently empty" trap from v2 applies again.
Chose a **regular** (uniform-width), modest grid instead of chasing the
tail: `Filter: "(x1 > -3) & (x1 < 5)"`, 8 bins of width 1 (note: a first
attempt using Python's `and` instead of `&` hit a latent
`workspace_builder.py` bug -- its filter-variable-extraction regex only
recognizes `&`/`|`, not `and`/`or`, so `and` got mis-parsed as a phantom
branch name, surfacing as an opaque `uproot` `SyntaxError` deep inside
`tree.arrays()`; use `&`/`|` with parenthesized clauses for any compound
`Filter` in this toolkit). Verified (500k
events/sample/variation, nominal/`nu_up`/`nu_dn`) comfortable minimum bin
counts (~600+ for `pos`, ~24,000+ for `neg`), signal loses ~0.006% of its
mass to the cut, background's SR yield reflects the filter by design
(~43-44% of its raw mass falls outside `(-3,5)`).

**Also archived**: all v2 datasets/results (`saved_datasets/`,
`output/{toy_study,train_quantile_regression,construction_study}/` and
their plots, the old visualization notebook) under an
`_archive_pre_1d_revert` suffix before regenerating anything.

## Fix: Migrad-bounds consistency across pipeline stages (histogram model)

**Found by**: user question ("are we evaluating with the same conditions
on migrad as in the higgs example (e.g. bounds)?") prompted a direct
comparison of every `perform_fit`/`perform_profile_scan`/
`perform_multi_profile_scan` call's `bounds=` argument across
`toy_study.py`, `train_quantile_regression.py`, and
`perform_construction_study.py`.

**Symptom**: for the histogram model, `toy_study.py` and
`train_quantile_regression.py` fit with `bounds=None` (`nu_pull` fully
unbounded), while `perform_construction_study.py` fit the same parameter
with `bounds=SCAN_BOUNDS` (`nu_pull` restricted to its physical/trained
range). This is a genuine train/test mismatch: the toy-fit smoke tests and
the QR calibration pool were built under different Migrad conditions than
the coverage evaluation that consumes that pool's trained QR models. (The
same asymmetry exists in the parent Higgs example's own scripts --
inherited, not introduced here -- so this fix does not just match Higgs's
convention, it corrects an inconsistency that already existed there too.)

**Fix**: added a `SCAN_BOUNDS = {"nu_pull": (gmm_analytic.pull_from_nu(-0.5),
gmm_analytic.pull_from_nu(0.5))}` constant to `toy_study.py` and
`train_quantile_regression.py` (mirroring `perform_construction_study.py`'s
existing definition), and wired it into both files' histogram-model fit
calls in place of `bounds=None`. Also updated the new
`study_qr_sample_size_mse.py` stage's toy-throwing helper (which mirrors
`train_quantile_regression.py`'s pool-building step) to import and use the
same `SCAN_BOUNDS` instead of its own `bounds=None`. All four
histogram-model pipeline stages now fit under identical Migrad conditions.
NSBI's `NSBI_BOUNDS` (which additionally bounds `mu`) was already applied
consistently everywhere and needed no change.

**Verified**: the full `run_binned_pipeline.sh` (all 4 stages) ran cleanly
under this fix, at the `[-1,10]` mu domain (see next section for why that
domain was then narrowed) -- `toy_study`/`train_quantile_regression`/
`perform_construction_study` all completed; whether the fix closes any of
the residual `nu`-dependent coverage degeneracy from the v2 results above
was not yet isolated (that run also carried the mu-domain and QR-crash
fixes below, so any coverage change can't be attributed to this fix
alone).

## Fix: mu's fit/scan/train domain narrowed from [-1,10] to [-1,5]

**Found by**: the `[-1,10]` domain (extending below the physical `mu>=0`
floor to smooth the boundary-driven coverage distortion, mirroring Higgs's
`mu_htautau`) was carried over from the parent `gaussian_mixture` example
without re-deriving the upper bound `10` for this variant -- `construction_study`'s
own true-mu grid only goes up to `3.0`, and the model's `mu/20:1`
signal-weak regime gives no reason to spend fit/scan/QR-training compute
out to `mu=10`.

**Empirical check before narrowing**: examined the completed
`[-1,10]`-domain construction_study run's own `construction_results.csv`
(33,000 toys, `mu_true in [0,3]` x `nu_true in [-0.5,0.5]`) for how often
each statistic's CI upper bound would exceed a `5.0` ceiling. 1-sigma
(every statistic, LRS + 9 FTS variants): **never** -- max observed 1-sigma
upper bound is 4.885 (LRS), no FTS variant exceeds 4.775. 2-sigma: a rare
tail exceeds 5 (15/32,877 LRS toys, 0.046%, max 5.325; each FTS variant
4-8/33,000 toys), always at the two highest true-mu grid points
(`mu_true=2.7` or `3.0`). Conclusion: `5.0` is fully safe for
`study_qr_sample_size_mse.py` (1-sigma only) and clips a negligible 2-sigma
tail elsewhere -- proceeded with `5.0`.

**Fix**: reduced every `mu` upper-bound field tied to the fit/scan/QR-training
domain from `10.0` to `5.0` throughout `config.pipeline.yaml`
(`parameter_fitting.scan.range`, `toy_study.test_statistics.scan_range`
+`.focus.{a,b}` + `.grid.points`' third true-mu value `8.0->5.0`,
`train_quantile_regression.priors.mu` +`.test_statistics.scan_range`
+`.statistics[FTS].focus_grid.{a,b}`, `construction_study.test_statistics.scan_range`
+`.statistics[FTS].focus_grid.{a,b}`, `qr_sample_size_study.test_statistics.scan_range`)
and the matching hardcoded `NSBI_BOUNDS["mu"]` constant in
`parameter_fitting.py`/`toy_study.py`/`train_quantile_regression.py`/
`perform_construction_study.py` (NSBI-only, currently deferred, kept
consistent so it doesn't silently drift from the config). The lower bound
`-1.0` is untouched. True-mu evaluation grids
(`construction_study.grid.mu`, `qr_sample_size_study.heldout.grid.mu`) were
already inside `[-1,5]` and needed no change. `perform_construction_study.py`'s
`MU_FLOOR=0.0` interval-clipping (`_construct_ci(..., floor=MU_FLOOR)`)
is independent of this domain and needed no change either.

## Fix: study_qr_sample_size_mse.py crashed on its first CatBoost fit

**Found by**: running `run_binned_pipeline.sh`'s new 4th stage for the
first time -- crashed immediately with
`_catboost.CatBoostError: ... Parameter alpha should contain at least two
quantiles separated by comma`.

**Root cause**: the script's `train_qr_algorithm(..., alpha=[alpha], ...)`
call wrapped its single 1-sigma alpha value in a list.
`quantile_regression.py`'s `train_qr_algorithm` dispatches on
`isinstance(alpha, Sequence)`: a bare `float` gets CatBoost's
single-quantile `Quantile` loss, but any `Sequence` -- including a
length-1 list -- gets `MultiQuantile`, which CatBoost itself rejects below
two quantiles. This script's config only ever defines one alpha level, so
it should never have taken the list/`MultiQuantile` path -- a script bug,
not a toolkit bug (the toolkit's other multi-alpha caller,
`train_quantile_regression.py`, correctly passes >=2 alphas).

**Fix**: pass `alpha=alpha` (bare float) instead of `alpha=[alpha]`, and
changed the corresponding prediction line from
`qr_model.predict(...)[0, 0]` to `qr_model.predict(...)[0]` -- a
single-quantile CatBoost regressor's `.predict()` returns a 1D array (one
value per row), not the `MultiQuantile` loss's 2D `(n_rows, n_alpha)`
array.

## Status

Verified end-to-end for the **histogram model only** (NSBI is explicitly
out of scope for now, per request -- its config/scripts were updated for
consistency but not run):
- `gmm_analytic.py`'s `__main__` self-check passes under v3's new formulas
  (`R_max(nu=0)=5.1053`, `R_max(nu=-1)=5.0000` exactly matching the
  derivation above).
- Full `run_binned_pipeline.sh` completed under v3 + the Migrad-bounds
  consistency fix at the (now-superseded) `[-1,10]` mu domain -- surfaced
  the `study_qr_sample_size_mse.py` CatBoost crash above (its first run).
- All three fixes (Migrad-bounds consistency, `[-1,10]->[-1,5]` mu domain,
  CatBoost single-alpha crash) are now applied together; a rerun of
  `run_binned_pipeline.sh` under all three is in progress/pending review
  as of this writing.

**Not yet done** (as of this writing):
- Confirming the just-launched full-pipeline rerun (all 4 stages,
  including `study_qr_sample_size_mse.py` for the first time
  successfully) completes cleanly and reviewing its output.
- Re-checking whether the `nu`-dependent coverage degeneracy persists,
  changes, or disappears now that there's no second dimension to trade off
  against and the bounds mismatch is fixed -- the actual test of whether
  either change helps.
- Any NRE training under the v3 geometry, and `parameter_fitting.py`
  (always builds both hist+NSBI workspaces, needs a `--model`-style flag
  for a histogram-only mode) -- both remain deferred with NSBI generally.
