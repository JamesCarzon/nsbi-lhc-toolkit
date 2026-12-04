"""Ground-truth analytic density/sampler for the 1D "spike-and-slab" mixture
model defined in ../model.tex:

    p(x; mu, nu) propto (mu/20) * N(x; 1, 1^2)
                       +          N(x; 2+nu, 5^2)

Signal ("pos") and background ("neg") are both 1D Gaussians with DIFFERENT
means and DIFFERENT scales. Only "neg" (background) depends on `nu`, an
additive shift on its mean (nominal `nu=0` -> background mean 2); "pos"
(signal) is fixed. A single scalar observable `x1` is used throughout the
pipeline (there is no second dimension in this design).

This design keeps the signal/background density ratio globally bounded --
signal's variance (1) is far smaller than background's (25), which is
sufficient (regardless of where the means sit) for the log-ratio's
quadratic form in `x` to have a strictly negative coefficient for every
`nu` (`nu` only shifts the linear/mean term, not the quadratic curvature):

    R_max(nu) = max_x[p_pos(x)/p_neg(x;nu)]

is finite for every `nu`. With nu_pos_tot=50, nu_neg_tot=1000 at mu=1,
keeping mu's fit domain safely non-negative-density down to mu=-1 requires
R_max(nu) <= nu_neg_tot/(1*nu_pos_tot) = 20. Verified numerically: R_max(nu)
is minimized at nu=-1 (R_max=5.0, where background's mean coincides with
signal's mean) and stays below 20 all the way out to nu in [-9.16, 7.16] --
comfortably covering the actual scanned/prior range of (-0.5, 0.5). See
KNOWN_ISSUES.md for the full derivation.

This module is NOT part of the NSBI fit itself (the fit uses trained
density-ratio estimators, exactly like the Higgs->tautau example) -- it is
the "physics simulator" used to generate training/toy data in
`simulate_gmm.py`, and the ground truth used in
`validate_nre_against_analytic.py` to check the trained ratios.
"""

import jax
import jax.numpy as jnp
import numpy as np

# Signal ("pos"): fixed mean/scale, no nu-dependence at all.
SIGNAL_MEAN = 1.0
SIGNAL_STD = 1.0

# Background ("neg"): mean shifts with nu; scale fixed.
BACKGROUND_STD = 5.0


def background_mean(nu):
    return 2.0 + nu


# Nominal nu=0 (background mean 2); Up/Dn templates at nu0 +- NU_DELTA.
# NU_DELTA=0.5 matches the scanned/prior range (-0.5, 0.5) exactly -- with
# NU0=0, pull_from_nu(nu) = nu/0.5, i.e. a simple rescaling (not the
# identity map used in the wider-range 2D version of this example).
NU0 = 0.0
NU_DELTA = 0.5

# Bounds on physical nu in every histogram-model fit/scan (SCAN_BOUNDS in toy_study.py,
# train_quantile_regression.py, perform_construction_study.py). Wider than the (-0.5, 0.5) range
# toys are thrown over: with the nu_pull constraint removed (ConstrainNuisances: false), nu_hat's
# spread is ~0.5 (std ~0.94 pulls), and +-0.5 left 23% of restricted fits at the true mu on a
# bound (+-1.5: ~3%; 2026-10-08 check, 40 toys). Outside +-0.5 the templates are extrapolated
# exponentially (RooFit strategy 5).
NU_FIT_RANGE = (-1.5, 1.5)


def pull_from_nu(nu):
    """Physical nu -> the dimensionless 'nu_pull' fit parameter actually
    optimized in config_fit_*.yml (nu_pull=0 at nu0, +-1 at the Up/Dn
    templates). Needed because sbi_parametric_model's NLL hardwires a
    Gaussian(0,1) penalty on every NormPlusShape systematic parameter --
    fitting the raw physical nu directly (a different scale) would bias
    every fit toward the wrong point."""
    return (nu - NU0) / NU_DELTA


def nu_from_pull(nu_pull):
    """Inverse of pull_from_nu: dimensionless fit parameter -> physical nu."""
    return NU0 + nu_pull * NU_DELTA


def component_logpdf(x, nu, process: str):
    """Log-density of a single (unweighted, unit-normalized) 1D Gaussian
    component. `process='pos'` (signal, fixed mean, no nu-dependence) or
    `'neg'` (background, mean shifts with `nu`). `x` has shape (...,)."""
    if process == "pos":
        mean, std = SIGNAL_MEAN, SIGNAL_STD
    elif process == "neg":
        mean, std = background_mean(nu), BACKGROUND_STD
    else:
        raise ValueError(f"process must be 'pos' or 'neg', got {process!r}")
    diff = x - mean
    return -0.5 * (diff / std) ** 2 - jnp.log(std * jnp.sqrt(2.0 * jnp.pi))


def mixture_logpdf(x, mu, nu):
    """Full mixture log-density (normalized: the mu/20 : 1 weights are
    divided by their sum, since they are not individually normalized in
    model.tex's `propto` expression). mu/20 : 1 matches simulate_gmm.py's
    50:1000 nominal (mu=1) event-count ratio."""
    w_pos = mu / 20.0
    w_neg = 1.0
    norm = w_pos + w_neg
    log_p_pos = component_logpdf(x, nu, "pos") + jnp.log(w_pos / norm)
    log_p_neg = component_logpdf(x, nu, "neg") + jnp.log(w_neg / norm)
    return jax.scipy.special.logsumexp(jnp.stack([log_p_pos, log_p_neg]), axis=0)


def mixture_pdf(x, mu, nu):
    return jnp.exp(mixture_logpdf(x, mu, nu))


def sample_component(n: int, nu: float, process: str, rng: np.random.Generator) -> np.ndarray:
    """Draw `n` iid events from one (unweighted) mixture component."""
    if process == "pos":
        mean, std = SIGNAL_MEAN, SIGNAL_STD
    elif process == "neg":
        mean, std = 2.0 + nu, BACKGROUND_STD
    else:
        raise ValueError(f"process must be 'pos' or 'neg', got {process!r}")
    return rng.normal(loc=mean, scale=std, size=n)


def sample_mixture(n: int, mu: float, nu: float, rng: np.random.Generator) -> np.ndarray:
    """Draw `n` iid events from the full weighted mixture."""
    w_pos = mu / 20.0
    p_pos = w_pos / (w_pos + 1.0)
    is_pos = rng.random(n) < p_pos
    n_pos = int(is_pos.sum())
    n_neg = n - n_pos

    x = np.empty(n)
    if n_pos > 0:
        x[is_pos] = sample_component(n_pos, nu, "pos", rng)
    if n_neg > 0:
        x[~is_pos] = sample_component(n_neg, nu, "neg", rng)
    return x


if __name__ == "__main__":
    # Quick self-check: sample_mixture's empirical mean should roughly
    # match the analytic mixture at a test (mu, nu) point, and mixture_pdf
    # should integrate to ~1 over a wide enough grid.
    rng = np.random.default_rng(0)
    mu_test, nu_test = 3.0, 0.3

    samples = sample_mixture(200_000, mu_test, nu_test, rng)
    w_pos = mu_test / 20.0
    p_pos = w_pos / (w_pos + 1.0)
    expected_mean = p_pos * SIGNAL_MEAN + (1 - p_pos) * (2.0 + nu_test)
    print("empirical mean:", samples.mean())
    print("expected mean (mixture-weighted):", expected_mean)

    grid_1d = np.linspace(-60, 60, 240001)
    pdf_vals = np.asarray(mixture_pdf(jnp.asarray(grid_1d), mu_test, nu_test))
    cell_width = grid_1d[1] - grid_1d[0]
    print("numerical integral of pdf over grid (~1 expected):", pdf_vals.sum() * cell_width)

    # R_max(nu=0) sanity check (numerical maximization; Nelder-Mead with a
    # tight tolerance for precision).
    from scipy.optimize import minimize
    res = minimize(lambda x: -float(component_logpdf(jnp.asarray(x[0]), 0.0, "pos")
                                     - component_logpdf(jnp.asarray(x[0]), 0.0, "neg")),
                    x0=np.array([1.0]), method="Nelder-Mead",
                    options={"xatol": 1e-10, "fatol": 1e-12})
    print(f"\nR_max(nu=0) = {np.exp(-res.fun):.4f} (expect 5.1053)")
    res = minimize(lambda x: -float(component_logpdf(jnp.asarray(x[0]), -1.0, "pos")
                                     - component_logpdf(jnp.asarray(x[0]), -1.0, "neg")),
                    x0=np.array([1.0]), method="Nelder-Mead",
                    options={"xatol": 1e-10, "fatol": 1e-12})
    print(f"R_max(nu=-1) = {np.exp(-res.fun):.4f} (expect 5.0000, the global minimum over nu)")
