# Known issues

## NSBI model NLL is NaN for most `nu` away from the Up/Dn templates (FIXED)

**Found by smoke-testing** `parameter_fitting.py` end-to-end (small then full
training runs) while building this example. **Fixed** by narrowing the
`nu` systematic's Up/Dn templating window -- see "Fix" below. Left in place
as a record of the failure mode and the reasoning, since the same trap is
easy to reintroduce (e.g. if the Up/Dn window is widened again later, or a
new NormPlusShape systematic is added with a similarly large physical
swing).

**Symptom**: `model_nsbi.model([mu, nu])` returns `nan` for most `nu` strictly
between the templated Up/Dn points (`nu=0` and `nu=pi/2`), even though it's
finite exactly *at* those two points and finite for `nu` above ~1.0. E.g.
with `mu=1` fixed:

```
nu=0.00  (alpha=-1.00)  NLL=1.98   (finite -- Dn template)
nu=0.10  (alpha=-0.87)  NLL=nan
nu=0.50  (alpha=-0.36)  NLL=nan
nu=0.785 (alpha= 0.00)  NLL=nan    (nominal!)
nu=0.80  (alpha= 0.02)  NLL=nan
nu=1.00  (alpha= 0.27)  NLL=4.17   (finite again)
nu=1.571 (alpha= 1.00)  NLL=6.20   (finite -- Up template)
```

**Root cause (confirmed empirically)**: `sbi_parametric_model`'s unbinned
NormPlusShape systematic handling (`_poly_interp`, HistFactory "strategy 5")
computes, per event, `pow_up = ratio_up(x)/ratio_nominal(x)` and
`pow_dn = ratio_dn(x)/ratio_nominal(x)`, then fits a degree-6 polynomial in
`alpha = (nu - nu0)/width` through `(pow_dn, 1, pow_up)` at
`alpha = (-1, 0, 1)`. Checking these ratios for the "pos" sample
(`saved_datasets/output_training_{nominal,systematics}/output_ratios_pos*/ratio_pos.npy`)
shows an enormous per-event dynamic range:

```
pow_up  percentiles [0,1,5,50,95,99,100]: 3.8e-09 ... 9.7e-01 ... 7.6e+07
pow_dn  percentiles [0,1,5,50,95,99,100]: 7.7e-09 ... 9.9e-01 ... 1.3e+08
```

With `pow_up`/`pow_dn` spanning ~16 orders of magnitude for some events, the
degree-6 interpolating polynomial overshoots and the resulting
`combined_var` (which multiplies the nominal expected density) goes
**negative** for those events over a broad interior range of `alpha` --
`log(negative density)` is exactly the NaN's source. This reproduces on both
the small (2-epoch) and full (30-epoch) trained networks, so it isn't simply
"undertrained" -- it looks structural to this example's specific systematic
design, not a bug in `nsbi_common_utils`.

**Why this example hits it and Higgs doesn't**: `config_fit_nsbi.yml`
deliberately templates the `nu` systematic's Up/Dn at the *domain edges*
(`nu=0`, `nu=pi/2`), i.e. `nu0 +- pi/4` -- a full rotation of both component
means, not a small perturbation. Higgs's `TES`/`JES` Up/Dn were small
(~0.2%) shifts, so `pow_up`/`pow_dn` stayed close to 1 everywhere and the
degree-6 polynomial never had room to swing negative. Templating `nu` at
this wide a swing was a deliberate scaffolding choice (see
`config_fit_nsbi.yml`'s comment) to keep every fit/toy value of `nu` inside
the templated range rather than extrapolating -- but it trades that for this
interpolation-stability problem instead.

**Where it didn't matter even before the fix**: the **histogram** model
never hit this -- its NormPlusShape morphing operates on aggregate bin
counts (which stay positive after reasonable binning, see the
`config_fit_histogram.yml` binning-edges note below), not per-event ratios
with pathological tails. `toy_study.py`/`train_quantile_regression.py`/
`perform_construction_study.py` are all configured to run on the histogram
model already (`hist_config`), matching Higgs's own precedent (its
construction study is histogram-only too) -- so the pipeline as scaffolded
was never blocked by this. Only `parameter_fitting.py`'s NSBI-vs-histogram
comparison, and `toy_study.py`'s optional `--models hist,nsbi` NSBI branch,
were affected -- and are now fixed too (see below).

**Fix applied**: `NormPlusShape` only supports one Nominal+Up+Dn triplet per
systematic -- true multi-anchor-point piecewise morphing isn't natively
supported (would need a custom shape-morphing model bypassing
`sbi_parametric_model`'s NLL, a much bigger build). The practical
equivalent within the existing single-triplet framework: **narrow the
Up/Dn window to `nu0 +- pi/16`** (`scripts/simulate_gmm.py`'s `NU_DELTA`,
was `nu0 +- pi/4` i.e. the domain edges). This confines the risky degree-6
polynomial (`_poly_interp`, used for `|alpha|<=1`) to a small, well-behaved
window around `nu0`; `nu` values further away now fall to `_exp_extrap`
(`|alpha|>1`), which is a **power law** (`varUp**alpha`/`varDown**(-alpha)`)
and therefore always positive by construction, however extreme
`pow_up`/`pow_dn` are -- it just becomes an increasingly rough
*approximation* far from the templates, not a NaN.

Verified after retraining `systematic_uncertainty_training.py` +
`data_nn_eval.py` with the new Up/Dn datasets: `model_nsbi.model([mu, nu])`
is finite across the full `mu in [0,10]`, `nu in [0, pi/2]` grid (21-point
scan in `nu`, 6-point scan in `mu`, all finite), and
`parameter_fitting.py`'s full NSBI-vs-histogram fit+scan runs cleanly (both
Migrad fits report "Valid Minimum", no warnings).

Caveat carried forward (not further validated): `_exp_extrap`'s power-law
extrapolation is only ever an *approximation* far from `nu0` -- unlike the
domain-edge-templated version, which guaranteed every scanned `nu` sat
inside the (differently risky) interpolated range. Sanity-check this with
`scripts/validate_nre_against_analytic.py` before trusting fit results near
the domain edges (`nu` close to 0 or `pi/2`).

## `mu` was almost totally unconstrained ("flat likelihood") -- wrong event-count normalization (FIXED)

**Found by inspection**: `toy_study.py` fits scattered wildly (fitted `mu` up
to ~500, for a parameter physically bounded to `[0,10]`) and the profile
likelihood in `mu` looked nearly flat.

**Root cause**: `sbi_parametric_model.throw_toy()` draws the observed
sample's total event count as **Poisson(expected yield)**, where the
expected yield is the sum of the sample "weights" in the ROOT files
(scaled by NormFactor `mu`). `scripts/simulate_gmm.py` set `pos`/`neg`'s raw
weights to sum to `1/100` and `1` -- correct for reproducing model.tex's
`mu/100 : 1` mixture *ratio*, but never scaled up to the actual `K=1000`
observed sample size model.tex specifies. Every toy was therefore drawing a
Poisson(~1) total event count instead of ~1000, giving the fit ~1000x less
information than intended.

Verified by computing the TRUE analytic likelihood directly (`gmm_analytic.py`,
bypassing the trained ratios/fit machinery entirely) at K=1000: it is
properly informative (e.g. `mu=10` vs `mu=1` gives `Delta(-2logL) ~ 76` for
K=1000 events) -- ruling out "the model is inherently this weak" and
confirming a data-generation bug instead.

**Fix applied**: scaled `POS_RAW_NORM`/`NEG_RAW_NORM` in `simulate_gmm.py`
by `K_TOTAL_EVENTS=1000` (keeping their ratio, hence the mu/100:1 mixture
weighting, unchanged). No NRE retraining needed -- the x1/x2 draws are
identical (weights don't affect sampling), only the weight column and
downstream Asimov weights/histogram normalizations changed.

Verified: total expected yield is now ~1000-1100 (was ~1);
`parameter_fitting.py`'s fitted `mu` Hesse error dropped from ~15-16 to 0.5,
landing exactly on the injected truth.

Note this makes the built model an **extended** (Poisson-count) likelihood
approximating model.tex's exact fixed-`K` formulation -- total event count
fluctuates around `K` rather than being exactly fixed, since
`sbi_parametric_model` doesn't support a literal fixed-N multinomial mode.
A good approximation at `K=1000` (relative Poisson spread ~3%), not a
literal implementation of "|D|=K is fixed".

## `nu` was fit as the raw physical angle -- but NormPlusShape systematics are always Gaussian(0,1)-constrained (FIXED)

**Found by inspection**: even after the K-normalization fix, NSBI's fitted
`nu` was biased toward `nu=0` for every toy tested, *regardless of the true
nu used to generate it* -- e.g. three independent toys thrown at
`nu_true=nu0=0.785` all had their NLL minimized at `nu=0`.

**Root cause**: `sbi_parametric_model`'s NLL hardwires a Gaussian(0,1)
penalty (`llr_constraints = sum(param_syst**2)`) on every parameter after
the leading block of `normfactor`-type parameters -- i.e. on any
`NormPlusShape` systematic, non-configurably (see
`_get_parameters`/`_nll_pure` in `sbi_parametric_model.py`). This is
standard HistFactory convention, but it assumes the systematic's fit
parameter is a **dimensionless "number of template-widths from nominal"**
value (0=nominal, +-1=Up/Dn templates) -- exactly how Higgs's `TES`/`JES`
are defined (their fit parameter *is* this dimensionless quantity, bounded
to `[-1,1]`). This example instead fit the **raw physical angle** `nu`
directly (`[0, pi/2]`), so the penalty term was literally `nu**2` --
minimized at `nu=0`, which is just a domain edge, not the nominal
`nu0=pi/4` where the Up/Dn templates actually live. Confirmed this also
explains why the histogram fit (unaffected by the NaN issue above) was
still biased: it landed at `nu~0.4` instead of near the true `0.785`, same
mechanism, just partially offset by the shape-likelihood term.

Note the toolkit's design here isn't compatible with an actually
*unconstrained* shape-morphing parameter -- `NormPlusShape` systematics are
always Gaussian-constrained by construction. A genuinely flat prior over
`nu` (as `model.tex`'s Theta domain implies) isn't directly representable
this way.

**Fix applied**: added `gmm_analytic.pull_from_nu`/`nu_from_pull` and
renamed the fit parameter (in both `config_fit_*.yml`) from `nu` to
`nu_pull = (nu - nu0)/NU_DELTA` -- matching Higgs's TES/JES convention
exactly. Physical `nu` is derived (`nu0 + nu_pull*NU_DELTA`) at the boundary
in `toy_study.py`/`train_quantile_regression.py`/`perform_construction_study.py`,
so `config.pipeline.yaml`'s priors/grids and the output CSVs stay expressed
in physical `nu` (matching `model.tex`), while the actual optimized/
constrained quantity is the dimensionless pull. No retraining needed --
only existing `output_training_systematics/*_nu_{Up,Dn}/` folders were
renamed to `*_nu_pull_{Up,Dn}/` to match the (unchanged) config paths.

Verified: NLL is now correctly minimized at the true `nu` for every toy
tested (previously always biased to `nu=0`), and the default-data NLL scan
peaks properly at `nu0`.

Since domain edges are `nu_pull=+-4` with the current `NU_DELTA=pi/16`, they
now incur a real (by the Gaussian nuisance-parameter convention, intended --
but deviating from `model.tex`'s flat `Theta` domain) penalty pulling toward
`nu0`. Widening `NU_DELTA` toward the domain half-width (`pi/4`) would make
that penalty milder but reintroduces the first issue's negative-density risk
-- these two constraints are in genuine tension with a single Up/Dn
template pair; see that entry's "Fix applied" for why true multi-anchor
morphing isn't natively supported.

## NSBI's `mu` likelihood surface doesn't track the true `mu` (FULLY FIXED)

**Found by inspection**, after both fixes above: `toy_study.py`'s NSBI fits
still land almost exactly at `mu=1` (the initial value, zero spread across
toys) regardless of the true `mu` used to generate the toy (tested at
`mu_true=3` and `8`). This is **not** an optimizer failure -- confirmed by
scanning the NSBI NLL directly across `mu` for a toy thrown at `mu_true=8`:
it's monotonically *worse* moving from `mu~1` toward `mu=8`
(`NLL(mu=1)=-13338.4` vs `NLL(mu=8)=-13277.2`, lower is better), and MIGRAD
correctly finds this actual (spurious) minimum -- the likelihood *surface
itself* doesn't track the truth, not the fit.

**First hypothesis (disproven)**: `mu` only enters the NSBI likelihood
through the "pos" sample's trained density ratio, which had the largest
residual against ground truth in `validate_nre_against_analytic.py` (~0.13
median / ~0.24 mean log-ratio error). Suspected this ratio was
undertrained/under-capacity. **Ruled out empirically**: computed the
Bayes-optimal BCE loss for the EXACT pos-vs-neg classification problem
analytically (balanced classes, two isotropic-covariance Gaussians at
`nu0`) via Monte Carlo -- `0.18750`. The trained network's actual validation
loss across all 30 epochs is `0.1868-0.1875` -- **statistically
indistinguishable from the Bayes-optimal floor**; it converges to this
within the first 1-2 epochs and stays there. The network is not
undertrained and cannot be meaningfully improved by more capacity, more
data, or more epochs -- it is already about as good as any classifier for
this task can be. (Separately confirmed the earlier-flagged "16 orders of
magnitude" ratio dynamic range is not a training pathology either: it's the
TRUE analytic ratio's behavior in the tails, `ratio = exp(2*t(x)/sigma^2)`,
which legitimately grows this large a few sigma out -- an artifact of nu the
problem, not the estimator.)

**Actual root cause, confirmed by reading `sbi_parametric_model.throw_toy`
directly**: for the unbinned channel, the toy's event *composition* is drawn
via `p = w_channel / w_sum` where `w_channel` is `self.weight_arrays_unbinned`
-- the FIXED, NOMINAL (`mu=1`) per-pool-point weight array, computed once at
model construction and used **regardless of the `param_vec` passed to
`throw_toy`**. Only the *total* event count (`n_toy`, via
`mu_rate_per_channel = self._get_expected_rate_unbinned(param_vec)`) reflects
the true `mu` -- the multinomial draw that decides *which* pool points
(hence the pos/neg-origin mixture proportion) get selected does not. So a
toy thrown at `mu_true=8` still has essentially the nominal `mu=1`
~1%/99% pos/neg composition (not the ~7% "pos" fraction `mu=8` actually
implies) -- just with a slightly larger total count, a difference far too
subtle to detect against Poisson noise. This is confirmed as *intentional*:
`throw_toy`'s own docstring calls it out explicitly --
"appropriate for modest deviations from nominal" -- and `toy_study.py`'s
grid (`mu_true` in `{0,3,8}` against a nominal `mu=1`) is nowhere near
modest (an 8x deviation).

This was originally a validity-range limit of `throw_toy`'s unbinned-channel
approximation, not a bug -- but we fixed it in the toolkit anyway (see
below), since NSBI-based `mu`-scanning is exactly what this example is
supposed to demonstrate. The **binned/histogram** channel never had this
limitation to begin with: its `toy_hist = rng.poisson(mu_binned)` recomputes
`mu_binned = self._get_expected_hist(param_vec)` -- the bin heights
themselves -- directly at the true parameter point, so its toy composition
always correctly reflected the true `mu`. This is presumably also why
Higgs's own `perform_construction_study.py` is histogram-only.

**Fix applied (toolkit-level, `sbi_parametric_model.py`)**: `throw_toy`'s
unbinned bootstrap now importance-reweights the fixed MC pool from nominal
to the true `param_vec` via the standard sampling-importance-resampling
(SIR) correction: `new_weight(x_i) = original_weight(x_i) *
dnu_dx(x_i; param_vec) / dnu_dx(x_i; nominal)`, where `dnu_dx` is the same
ratio-based per-event intensity `model()`'s NLL already uses internally.
Dividing by the (cached) nominal density rather than using
`dnu_dx(param_vec)` directly is deliberate -- it cancels most of the ratio
estimator's shared approximation error at the nominal point, so deviations
from nominal are driven by the *change* in the trained ratio rather than
its absolute (noisier) value. Added `sbi_parametric_model._get_expected_density_unbinned`
(a new public-ish method) backed by a newly-compiled `self._jit_dnu_dx`
(mirrors `self._jit_nll`'s stacked-pytree pattern) -- **this jitting is not
optional**: an earlier version computed the same math eagerly over the
per-sample dicts, which meant ~10 unfused ops dispatched individually over
the full (potentially large, here 1M-element) unbinned pool on *every
single toy* -- turned toy throwing from ~0.02s/call into several
seconds/call and nearly saturated GPU memory. Verified a **complete no-op
at the nominal parameter point** (bit-for-bit identical toy output to the
pre-fix code for the same seed, confirmed on both this example and Higgs's
own NSBI model) -- this is a strict extension of `throw_toy`'s validity
range, not a behavior change for existing (nominal-adjacent) usage.

Verified directly: a toy thrown at `mu_true=8` (nominal is `mu=1`) now
realizes a ~7% "pos" fraction (matching `mu=8`'s true implied composition)
instead of the previous ~1% (nominal's composition, regardless of the true
`mu` passed in).

**New problem this surfaced (see the "Migrad needs 1000s of function
evaluations" entry below)**: fixing the toy composition made the NSBI
likelihood *properly sensitive* to `mu` for the first time -- which also
means an unbounded Migrad fit now has real curvature to get lost in near
this example's grid's boundary values, a pathology the old (uninformative)
toy composition had been inadvertently masking. See that entry for the
fix (bounds, NSBI-only).

**Residual problem found after both fixes above, then root-caused and fixed
too**: a full `toy_study.py` run (`n_toys=20`, histogram + NSBI, with
NSBI-only bounds from the entry below) showed the histogram model correctly
tracking `mu` across the whole grid, but NSBI was uneven -- `mu_true=0`
fit essentially perfectly, `mu_true=8` tracked noisily (mean `6.6`, std
`4.7`), and **`mu_true=3` collapsed to the lower bound in all 60/60 toys**
(mean `~8e-9`). Root-caused by direct experiment: an isolated test of the
*exact same toy* (same seed, same true `mu=3`) gave a perfectly sane fit
(`mu~4`) when run against a freshly-built model, but collapsed to `mu=0`
when run after replaying ~60-80 prior `throw_toy`/`set_observed_data`/
`perform_fit` cycles on the *same* model instance first -- i.e. this was
never about which `mu` was true, it was about how many prior toys had
already been processed by that model object. `toy_study.py`'s loop builds
each model **once** and reuses it across the entire grid x toy loop, so
this degradation compounds across a full run.

**Actual root cause**: `throw_toy`'s bootstrap-resampling base,
`original_weights = np.asarray(self.weight_arrays_unbinned)`, reads the
**same attribute** `set_observed_data()` overwrites with each toy's
realized (sparse -- only ~1000 of ~1,000,000 pool points nonzero) weight
array. So every `throw_toy()` call after the first was silently
bootstrap-resampling from the *previous toy's already-depleted pool*
instead of the original dense nominal MC pool -- the pool of candidate
points to draw from shrinks toward whatever handful of points survived
the previous toy's multinomial draw, degrading further with every
subsequent call. This is a genuine pre-existing bug in `throw_toy`'s
original implementation (confirmed the same `self.weight_arrays_unbinned`
pattern predates any of this session's changes) -- not something the
composition-reweighting fix introduced, and not specific to this example;
it would affect **any** repeated `throw_toy` usage on one model instance,
including Higgs's own `toy_study.py`.

**Fix applied (toolkit-level, `sbi_parametric_model.py`)**: cache the
original nominal pool weights in a separate, never-mutated attribute,
`self._nominal_pool_weights_unbinned`, set once in `__init__` right after
`self.weight_arrays_unbinned` is first populated (before any
`set_observed_data()` call could ever touch it). `throw_toy` now reads
`self._nominal_pool_weights_unbinned` instead of the mutable
`self.weight_arrays_unbinned` for its resampling base.

Verified exhaustively:
- The identical isolated toy that collapsed after 60-80 warm-up calls now
  reproduces the fresh-model result bit-for-bit (`NLL` scan values match to
  the last printed digit, fitted `mu=4.0130` in both cases).
- A 40-call sequential regression test on **Higgs's own** NSBI model shows
  no degradation trend (first-10/last-10 sequential-toy means ~2.9 vs
  ~2.76, one unrelated outlier) -- the fix doesn't change Higgs's
  nominal-adjacent behavior.
- A full, clean `toy_study.py` run (`n_toys=20`, both models, freshly
  cleared results file) now gives, for NSBI: `mu_true=0,3,8` -> fitted
  means `0.05, 3.01, 7.69` -- matching the histogram model's quality
  (`0.97, 3.04, 8.22`) for the first time. `nu` tracking is likewise
  accurate (`nu_true=0.785` -> fitted mean `0.796`). Zero NaN, zero
  duplicates, no timing blowups (NSBI max `fit_time` `1.0s`).

**This was the actual root cause of the entire "NSBI's mu likelihood
doesn't track truth" investigation** -- not a fundamental NSBI/density-ratio
sensitivity limit, not a ratio-training-quality issue (both were
investigated and ruled out above), just a stale-pool bug in toy generation.
The histogram model is no longer the only trustworthy one for `mu`-scanning
studies -- NSBI is now equally reliable.

## NSBI Migrad fits/scans occasionally need 1000s of function evaluations at boundary grid points (FIXED, NSBI-only)

**Found by inspection**: after the `throw_toy` composition-reweighting fix
above (which made the NSBI likelihood properly sensitive to `mu` for the
first time), a full `toy_study.py` run that previously took ~22 minutes
became dramatically slower -- some individual (toy, grid-point) NSBI
fit+scan combinations took **60-186 seconds** (vs. ~2-4.5s typical), with
Migrad needing **~1900-2700 function evaluations** (vs. ~30-50 typical).
Initially suspected shared-GPU contention (another user's job was in fact
running concurrently) and a JIT-compilation issue in the new
`_get_expected_density_unbinned` (real, and fixed separately -- see the
entry above) -- but neither fully explained it: the same slowness
reproduced on a completely idle, dedicated GPU (`ghidorah1`, 0% utilization
before our job started).

**Root cause**: `inference.perform_fit()` never applies Minuit bounds, even
though `config_fit_nsbi.yml`'s `mu` NormFactor specifies `Bounds: [0, 10]`
-- this is the exact issue Higgs's own `KNOWN_ISSUES.md` documents. Before
the `throw_toy` fix, the NSBI likelihood was so uninformative in `mu` that
an unbounded Migrad had nowhere problematic to wander. After that fix, the
likelihood has real curvature -- and this example's `toy_study.py` grid
deliberately tests boundary values (`mu` in `{0, 8}`, `nu` at the domain
edges `{0, pi/2}`), where an unbounded fit occasionally wanders into a
degenerate region for a *particular* toy's realized data and struggles to
converge. Confirmed the effect is genuinely per-toy, not per-grid-point:
strategy 0/1/2 comparisons at the identical grid point with the identical
rng seed sometimes converged in ~30 evaluations and sometimes needed
~2000+ -- ruling out simply lowering the Migrad strategy (from 2 to 0/1) as
a fix, since it doesn't reliably help and strategy 0 occasionally fails to
converge at all (`valid=False`) instead of just being slow.

**Fix applied, scoped to NSBI only** (explicit request -- the histogram
model already works correctly and should not be touched): added an
optional `bounds` parameter to `inference.perform_fit()` (default `None`,
so every existing caller -- including this example's own histogram-model
fits and everything in Higgs -- is completely unaffected unless it opts
in). `perform_profile_scan`/`_scan_with_rmle` already had a `bounds`
parameter (used by `perform_construction_study.py`); `perform_fit` did not.
`toy_study.py` and `parameter_fitting.py` now define an `NSBI_BOUNDS =
{"mu": (0, 10), "nu_pull": (pull_from_nu(0), pull_from_nu(pi/2))}` dict and
pass it to `perform_fit`/`perform_profile_scan` **only when
`model_type == "nsbi"`** -- the histogram branch always passes
`bounds=None`.

Verified: re-ran the exact (grid point, rng seed) combinations that
previously took 60-186s -- all now complete in 2-3.4s with `valid=True` and
normal nfcn (42-70). A full `toy_study.py` run (`n_toys=20`, both models)
that previously would not finish in any reasonable time now completes in
~25 minutes with sane per-fit timing throughout (NSBI max `fit_time` across
all 360 fits: 3.85s) and zero NaN/out-of-bounds fitted values.

## Binned histogram binning must avoid empty bins in any single (sample, variation)

**Found and fixed** while building this example. `WorkspaceBuilder`'s
NormPlusShape morphing for the *binned* model divides the up/dn-shifted
histogram by the nominal one bin-by-bin; a bin count of exactly 0 in one
variation (even if nonzero in another) produces `0/x` or `x/0` -> NaN NLL.
The original `+-3.5` binning in `config_fit_histogram.yml` had exactly this
problem in its outermost bins for the "pos"/"neg" samples' tails; the range
was narrowed to `+-2.5` (still thin in the outer bins, ~2 raw events at the
extremes) to eliminate the exact zeros. If this proves fragile once real
toy studies run at scale, revisit with coarser edges or more simulated
events per sample (`simulate_gmm.n_events_per_sample`).

## Next steps:

- Try a spike-and-slab type S/B model where S is narrow and overlaps B
- Use QR train size of 100_000
- Define focus functions and scans over parameter space padded to [-1, infty), but still clip to [0, infty) as in Higgs example