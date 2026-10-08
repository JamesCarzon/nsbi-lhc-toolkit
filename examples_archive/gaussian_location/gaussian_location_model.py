"""Closed-form Gaussian-location-scale model: X_1..X_n ~ N(mu, sigma^2) iid,
mu (POI) in [0, 5), sigma (NP) in (1, 3).

No Minuit/JAX anywhere -- for a fixed candidate mu, the profile MLE of sigma
is exactly sigma_hat(mu) = sqrt(mean((x_i - mu)^2)), so the profiled
-2*logL(mu) is closed-form:

    -2*logL(mu) = n*log(2*pi*sigma_hat(mu)^2) + n

LRS/FTS construction from that raw profiled-NLL array mirrors
nsbi_common_utils.inference.inference._to_test_statistic exactly (min-
subtract for LRS; a focus-weighted Riemann-sum denominator for FTS), just
reimplemented here as a plain function since there's no Minuit fit object to
attach it to.
"""
import itertools

import numpy as np
import yaml

MU_BOUNDS = (0.0, 5.0)
SIGMA_BOUNDS = (1.0, 3.0)


def simulate(mu0, sigma0, n, rng):
    """One toy: n iid draws from N(mu0, sigma0^2)."""
    return rng.normal(mu0, sigma0, size=n)


def restricted_sigma_mle(x, mu_grid):
    """Restricted MLE of sigma at each fixed candidate mu: sigma_hat(mu) =
    sqrt(mean((x_i - mu)^2)) -- the OBSERVABLE quantity a real experiment
    has at each scan point (unlike the unknown true sigma), used as the
    quantile regression's second feature exactly like the Higgs example
    uses restricted_mle["TES"] rather than the true TES.

    x: (..., n). mu_grid: (M,). Returns (..., M)."""
    x = np.asarray(x)
    mu_grid = np.asarray(mu_grid)
    resid = x[..., :, None] - mu_grid[None, :]  # (..., n, M)
    return np.sqrt(np.mean(resid ** 2, axis=-2))  # (..., M)


def profile_nll(x, mu_grid, sigma_hat=None):
    """Closed-form profiled -2*logL(mu) over mu_grid, for one toy's data x
    (shape (n,)). Vectorized: broadcasts x against mu_grid.

    Also accepts x of shape (n_toys, n) to profile many toys at once,
    returning shape (n_toys, len(mu_grid)). Pass a precomputed `sigma_hat`
    (from restricted_sigma_mle) to avoid recomputing it."""
    x = np.asarray(x)
    n = x.shape[-1]
    if sigma_hat is None:
        sigma_hat = restricted_sigma_mle(x, mu_grid)
    return n * np.log(2 * np.pi * sigma_hat ** 2) + n


def to_test_statistic(scan_points, nll_raw, focus_function):
    """nll_raw: (..., M) raw (non-min-subtracted) profiled -2*logL over
    scan_points (shape (M,)). focus_function=None -> LRS; a frozen
    trunct(...) distribution -> FTS. Mirrors
    nsbi_common_utils.inference.inference._to_test_statistic."""
    nll_raw = np.asarray(nll_raw)
    if focus_function is None:
        return nll_raw - nll_raw.min(axis=-1, keepdims=True)

    scan_points = np.asarray(scan_points)
    log_L = -0.5 * nll_raw

    diffs = np.diff(scan_points)
    dx = float(diffs.mean()) if diffs.size > 0 else 1.0
    weights = focus_function.pdf(scan_points) * dx
    weights = weights / weights.sum()

    log_shift = log_L.max(axis=-1, keepdims=True)
    integral = np.sum(weights * np.exp(log_L - log_shift), axis=-1, keepdims=True)
    denom_nll_scale = -2.0 * (np.log(integral) + log_shift)
    return nll_raw - denom_nll_scale


def load_statistics_config(test_statistics_cfg):
    """Expand a `statistics` config list into a flat {name: focus_dict_or_None}
    mapping -- ported as-is from
    examples/FAIR_universe_Higgs_tautau/scripts/toy_study.py's
    load_statistics_config (model-agnostic, no adaptation needed)."""
    statistics = {}
    for entry in test_statistics_cfg["statistics"]:
        if "focus_grid" in entry:
            grid = entry["focus_grid"]
            swept_keys = [k for k, v in grid.items() if isinstance(v, list)]
            fixed = {k: v for k, v in grid.items() if k not in swept_keys}
            for combo in itertools.product(*(grid[k] for k in swept_keys)):
                combo_dict = dict(zip(swept_keys, combo))
                name = entry["name_template"].format(**combo_dict)
                statistics[name] = {**fixed, **combo_dict}
        else:
            statistics[entry["name"]] = entry["focus"]
    return statistics


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)
