"""Ground-truth analytic density/sampler for the 2D Gaussian mixture model
defined in ../model.tex:

    p(x; mu, nu) propto (mu/100) * N(x; [cos(nu), sin(nu)], 0.7^2 I2)
                       +           N(x; [-cos(nu), -sin(nu)], 0.7^2 I2)

`mu` is the POI (mixture weight, in units of 1/100), `nu` rotates both
component means. This module is NOT part of the NSBI fit itself (the fit
uses trained density-ratio estimators, exactly like the Higgs->tautau
example) -- it is the "physics simulator" used to generate training/toy data
in `simulate_gmm.py`, and the ground truth used in
`validate_nre_against_analytic.py` to check the trained ratios.
"""

import jax
import jax.numpy as jnp
import numpy as np

SIGMA = 0.7

# Shared with simulate_gmm.py and validate_nre_against_analytic.py so the two
# never drift apart (they did once already -- see KNOWN_ISSUES.md).
NU0 = 0.7853981633974483        # pi/4 -- nominal, matches config_fit_*.yml's Systematics.Nominal
NU_DELTA = 0.19634954084936207  # pi/16 -- Up/Dn templated close to nu0, not the domain edges;
                                 # see KNOWN_ISSUES.md's first entry for why.


def pull_from_nu(nu):
    """Physical nu -> the dimensionless 'nu_pull' fit parameter actually
    optimized in config_fit_*.yml (nu_pull=0 at nu0, +-1 at the Up/Dn
    templates). Needed because sbi_parametric_model's NLL hardwires a
    Gaussian(0,1) penalty on every NormPlusShape systematic parameter --
    fitting the raw physical nu directly (nu_pull's inverse mapping) would
    apply that penalty around nu=0, not around nu0, biasing every fit
    toward the domain edge regardless of the data. See KNOWN_ISSUES.md's
    second entry."""
    return (nu - NU0) / NU_DELTA


def nu_from_pull(nu_pull):
    """Inverse of pull_from_nu: dimensionless fit parameter -> physical nu."""
    return NU0 + nu_pull * NU_DELTA


def component_mean(nu, sign: int):
    """Mean of one mixture component. `sign=+1` -> 'pos' sample, `sign=-1`
    -> 'neg' sample (matches model.tex's +-[cos(nu), sin(nu)])."""
    return sign * jnp.array([jnp.cos(nu), jnp.sin(nu)])


def component_logpdf(x, nu, sign: int):
    """Log-density of a single (unweighted, unit-normalized) 2D isotropic
    Gaussian component at rotation angle `nu`. `x` has shape (..., 2)."""
    mean = component_mean(nu, sign)
    diff = x - mean
    return (
        -0.5 * jnp.sum(diff**2, axis=-1) / SIGMA**2
        - jnp.log(2.0 * jnp.pi * SIGMA**2)
    )


def mixture_logpdf(x, mu, nu):
    """Full mixture log-density (normalized: the mu/100 : 1 weights are
    divided by their sum, since they are not individually normalized in
    model.tex's `propto` expression)."""
    w_pos = mu / 100.0
    w_neg = 1.0
    norm = w_pos + w_neg
    log_p_pos = component_logpdf(x, nu, +1) + jnp.log(w_pos / norm)
    log_p_neg = component_logpdf(x, nu, -1) + jnp.log(w_neg / norm)
    return jax.scipy.special.logsumexp(jnp.stack([log_p_pos, log_p_neg]), axis=0)


def mixture_pdf(x, mu, nu):
    return jnp.exp(mixture_logpdf(x, mu, nu))


def sample_component(n: int, nu: float, sign: int, rng: np.random.Generator) -> np.ndarray:
    """Draw `n` iid events from one (unweighted) mixture component."""
    mean = np.array([sign * np.cos(nu), sign * np.sin(nu)])
    cov = (SIGMA**2) * np.eye(2)
    return rng.multivariate_normal(mean, cov, size=n)


def sample_mixture(n: int, mu: float, nu: float, rng: np.random.Generator) -> np.ndarray:
    """Draw `n` iid events from the full weighted mixture."""
    w_pos = mu / 100.0
    p_pos = w_pos / (w_pos + 1.0)
    is_pos = rng.random(n) < p_pos
    n_pos = int(is_pos.sum())
    n_neg = n - n_pos

    x = np.empty((n, 2))
    if n_pos > 0:
        x[is_pos] = sample_component(n_pos, nu, +1, rng)
    if n_neg > 0:
        x[~is_pos] = sample_component(n_neg, nu, -1, rng)
    return x


def signed_projection(x, nu):
    """t(x) = x1*cos(nu) + x2*sin(nu) -- the signed projection of `x` onto
    the pos/neg component-separation axis at angle `nu`. Since both
    components share the same isotropic covariance, this linear projection
    is the optimal (LDA-equivalent) 1D discriminant at a fixed `nu` -- used
    as the histogram baseline's binning variable (see config_fit_histogram.yml),
    playing the role Higgs's trained `presel_score` played there, but computed
    directly from the known geometry instead of a trained network."""
    x = np.asarray(x)
    return x[..., 0] * np.cos(nu) + x[..., 1] * np.sin(nu)


if __name__ == "__main__":
    # Quick self-check: sample_mixture's empirical mean/cov should roughly
    # match the analytic mixture at a test (mu, nu) point, and mixture_pdf
    # should integrate to ~1 over a wide enough grid.
    rng = np.random.default_rng(0)
    mu_test, nu_test = 3.0, 0.6

    samples = sample_mixture(200_000, mu_test, nu_test, rng)
    w_pos = mu_test / 100.0
    p_pos = w_pos / (w_pos + 1.0)
    expected_mean = p_pos * np.array([np.cos(nu_test), np.sin(nu_test)]) + \
        (1 - p_pos) * (-np.array([np.cos(nu_test), np.sin(nu_test)]))
    print("empirical mean:", samples.mean(axis=0))
    print("expected mean (component-mixture weighted):", expected_mean)

    grid_1d = np.linspace(-4, 4, 401)
    gx, gy = np.meshgrid(grid_1d, grid_1d)
    grid_pts = jnp.array(np.stack([gx.ravel(), gy.ravel()], axis=-1))
    pdf_vals = np.asarray(mixture_pdf(grid_pts, mu_test, nu_test))
    cell_area = (grid_1d[1] - grid_1d[0]) ** 2
    print("numerical integral of pdf over grid (~1 expected):", pdf_vals.sum() * cell_area)
