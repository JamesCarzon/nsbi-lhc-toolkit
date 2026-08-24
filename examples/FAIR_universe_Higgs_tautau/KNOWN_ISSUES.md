# Known issues

## NSBI toy fits diverge: Minuit parameter bounds are recorded but never applied

**Symptom**: fitting `sbi_parametric_model` (NSBI, unbinned) against a real
(non-Asimov, Poisson-fluctuated) toy dataset — via `scripts/toy_study.py` —
occasionally converges to wildly unphysical values (e.g. `TES ~ 1800`,
`mu_htautau ~ 100+`), with Minuit still reporting a "Valid Minimum" and
"Covariance accurate". The histogram (binned) model does not show this
behavior; only the unbinned NSBI model does.

**Root cause**: `workspace_builder.py` extracts per-parameter `Bounds` from
the fit config YAML into `parameter["bounds"]` (see
`ConfigManager`/`WorkspaceBuilder`, ~lines 360–384), but
`inference.py`'s `perform_fit()` never applies them to the `Minuit` object
(no `m.limits[...]` call anywhere in that file). So even the
`mu_htautau`/`mu_ztautau`/`mu_ttbar` bounds (`[0, 10]`) that *are* specified
in `config_fit_nsbi.yml`/`config_fit_histogram.yml` are silently not
enforced, and `TES`/`JES` have no `Bounds:` entry at all — completely
unconstrained.

This was invisible until now because every existing fit in this repo
(`parameter_fitting.py`) only ever fits the single, smooth Asimov dataset,
which sits comfortably near the well-behaved region and never needs Minuit
to explore far enough to hit this. Real toy fluctuations (via
`throw_toy`/`set_observed_data`) do explore that far, and for the unbinned
model there's nothing stopping Minuit from wandering into the
`|TES| > 1` / `|JES| > 1` region — where the trained systematic
interpolation switches to unbounded exponential extrapolation
(`_exp_extrap` in `sbi_parametric_model.py`) — and finding a spurious
minimum there.

**Proposed fix**:
1. In `inference.py`'s `perform_fit()`, apply each parameter's recorded
   bounds to the `Minuit` object, e.g. `m.limits[name] = bounds` for every
   parameter that has one, pulled from the workspace's `measurement`
   config (`self.measurement_param_dict` in `sbi_parametric_model`, or
   threaded through similarly to `list_parameters`).
2. Add sensible `Bounds:` entries for `TES` and `JES` in both
   `config_fit_nsbi.yml` and `config_fit_histogram.yml` (currently unset)
   — e.g. `[-3, 3]` or similar, informed by how far past the trained
   `|alpha| <= 1` interpolation region the extrapolation is trusted to
   behave sensibly.

**Current workaround**: `scripts/toy_study.py` supports `--models hist` to
run the toy study on the histogram model only, skipping NSBI until this is
fixed.
