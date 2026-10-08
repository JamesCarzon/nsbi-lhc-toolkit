"""Asymptotic critical values for the LRS and FTS test statistics of a binned
:class:`~nsbi_common_utils.models.sbi_parametric_model`.

The binned NLL (in -2 log L units) is

.. math::

    -2 \\sum_b [n_b \\log \\lambda_b(\\theta) - \\lambda_b(\\theta)] + \\sum_{j \\ge u} \\theta_j^2,

where the second sum runs over the constrained (NormPlusShape) parameters, i.e. indices at or
after ``model.num_unconstrained_param``. Its expected Fisher information (in log L units) is
therefore

.. math::

    J(\\theta) = \\sum_b \\frac{\\nabla\\lambda_b \\nabla\\lambda_b^\\top}{\\lambda_b} + D,

with :math:`D` the diagonal matrix that is 1 for each constrained parameter (log L contains
:math:`-\\theta_j^2/2`) and 0 otherwise. The effective information for the parameter of interest
is the Schur complement of its block against all other parameters,
:math:`J_e = J_{pp} - J_{p,-p} J_{-p,-p}^{-1} J_{-p,p}`.

Critical values at level ``alpha`` (a probability, e.g. 0.6827 for 1 sigma), one parameter of
interest:

* LRS (Wilks): :math:`\\chi^2_{1}{}^{-1}(\\alpha)`.
* FTS, wide focus (:func:`fts_cutoff`, C_A; Laplace approximation of the focus-weighted integral,
  valid when the focus is flat on the likelihood scale, rho -> inf):
  :math:`\\chi^2_{1}{}^{-1}(\\alpha) + \\log 2\\pi - \\log J_e + 2 \\log f(\\mu)`, with ``f`` the
  focus density.
* FTS, Gaussian product (:func:`fts_cutoff_gaussian_product`, C_B; focus and likelihood both
  treated as Gaussians, valid for rho = J_e var_f of order one and interpolating to C_A as
  rho -> inf): with :math:`a = \\sqrt{J_e}(\\mu - c)` for a focus of mean c and variance var_f,
  :math:`-\\log(1+\\rho) - a^2/\\rho + \\frac{\\rho}{1+\\rho} Q_\\alpha(\\chi^2_1(a^2/\\rho^2))`.
  A non-Gaussian focus is moment-matched (:func:`focus_moments`).

``J_e`` is the total effective information, evaluated at the tested value with the nuisances at
their restricted MLE there (the plug-in convention).
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special, stats

jax.config.update("jax_enable_x64", True)


def _expected_hist_jacobian(model):
    """Compiled, batched (lambda, d lambda / d theta) of ``model``'s expected histogram, cached on
    the model instance (the closure captures that instance's yields and templates)."""
    if model.channels_unbinned:
        raise NotImplementedError(
            f"Expected information is only implemented for binned models; this model has unbinned "
            f"channels {model.channels_unbinned}.")
    if not hasattr(model, "_asymptotics_hist_and_jac"):
        def hist_and_jac(theta):
            return model._get_expected_hist(theta), jax.jacfwd(model._get_expected_hist)(theta)
        model._asymptotics_hist_and_jac = jax.jit(jax.vmap(hist_and_jac))
    return model._asymptotics_hist_and_jac


def expected_information(model, param_vecs):
    """Expected Fisher information J(theta) of a binned ``sbi_parametric_model``.

    Parameters
    ----------
    model : sbi_parametric_model
        Binned-only model (raises ``NotImplementedError`` otherwise).
    param_vecs : array-like, shape (P,) or (N, P)
        Parameter point(s), ordered as ``model.list_parameters``.

    Returns
    -------
    np.ndarray, shape (P, P) or (N, P, P)
    """
    theta = np.asarray(param_vecs, dtype=float)
    single = theta.ndim == 1
    theta = np.atleast_2d(theta)
    lam, grad = _expected_hist_jacobian(model)(jnp.asarray(theta))  # (N, B), (N, B, P)
    lam, grad = np.asarray(lam), np.asarray(grad)
    J = np.einsum("nbi,nbj->nij", grad, grad / lam[:, :, None])
    constrained = np.arange(theta.shape[1]) >= model.num_unconstrained_param
    J[:, constrained, constrained] += 1.0
    return J[0] if single else J


def effective_information(J, poi_index):
    """Schur complement of the ``poi_index`` block of J against all other parameters.

    J : array-like, shape (P, P) or (N, P, P). Returns a float or an array of shape (N,)."""
    J = np.asarray(J, dtype=float)
    others = [i for i in range(J.shape[-1]) if i != poi_index]
    J_pp = J[..., poi_index, poi_index]
    if not others:
        return J_pp
    J_po = J[..., poi_index, others]                   # (..., P-1)
    J_oo = J[..., others, :][..., :, others]           # (..., P-1, P-1)
    return J_pp - np.einsum("...i,...i->...", J_po, np.linalg.solve(J_oo, J_po[..., None])[..., 0])


def wilks_cutoff(alpha):
    """LRS critical value at level ``alpha`` for one parameter of interest."""
    return stats.chi2.ppf(alpha, 1)


def fts_cutoff(alpha, log_je, log_focus):
    """FTS plug-in critical value at level ``alpha``: chi2_1^{-1}(alpha) + log 2 pi - log J_e
    + 2 log f. ``log_je`` and ``log_focus`` broadcast (e.g. arrays over a scan grid)."""
    return stats.chi2.ppf(alpha, 1) + np.log(2 * np.pi) - np.asarray(log_je) + 2 * np.asarray(log_focus)


def focus_moments(focus, n=20001):
    """(mean, variance) of a frozen focus distribution, by trapezoidal quadrature over its support
    (clipped to the 1e-12 / 1 - 1e-12 quantiles if unbounded). Works for ``trunct`` at every df,
    including df = inf, where its analytic ``stats()`` returns NaN."""
    lo, hi = focus.support()
    if not np.isfinite(lo):
        lo = focus.ppf(1e-12)
    if not np.isfinite(hi):
        hi = focus.ppf(1 - 1e-12)
    x = np.linspace(lo, hi, n)
    w = focus.pdf(x)
    norm = np.trapz(w, x)
    mean = np.trapz(x * w, x) / norm
    var = np.trapz((x - mean) ** 2 * w, x) / norm
    return float(mean), float(var)


def fts_cutoff_gaussian_product(alpha, log_je, mu, focus_mean, focus_var):
    """FTS critical value at level ``alpha`` from the Gaussian-product approximation (C_B), for one
    parameter of interest tested at ``mu``, with a Gaussian focus of mean ``focus_mean`` and
    variance ``focus_var`` (moment-match a non-Gaussian focus with :func:`focus_moments`):

        rho = J_e var_f,  a = sqrt(J_e) (mu - focus_mean),
        C_B = -log(1 + rho) - a^2 / rho + rho / (1 + rho) * Q_alpha(chi2_1(nc = a^2 / rho^2)).

    ``log_je`` and ``mu`` broadcast (e.g. arrays over a scan grid or over toys)."""
    log_je, mu = np.broadcast_arrays(np.asarray(log_je, dtype=float), np.asarray(mu, dtype=float))
    je = np.exp(log_je)
    rho = je * focus_var
    a2 = je * (mu - focus_mean) ** 2
    quantile = _ncx2_1dof_quantile(alpha, a2 / rho ** 2)
    cutoff = -np.log1p(rho) - a2 / rho + rho / (1 + rho) * quantile
    return cutoff if cutoff.ndim else float(cutoff)


_NCX2_TABLE_SIZE = 20001
_ncx2_tables = {}


def _ncx2_1dof_quantile_table(alpha):
    """Nodes t in [0, 1] and g(t) = sqrt(Q) - b, where b = t / (1 - t) and Q is the alpha-quantile of
    (w - b)^2, w ~ N(0, 1) (a noncentral chi2_1 with noncentrality b^2). sqrt(Q) = s solves
    Phi(b + s) - Phi(b - s) = alpha, found by vectorised bisection (exact to rounding, including
    b -> inf, where g -> Phi^{-1}(alpha))."""
    t = np.linspace(0.0, 1.0, _NCX2_TABLE_SIZE)
    b = t[:-1] / (1.0 - t[:-1])
    lo, hi = np.zeros_like(b), b + 10.0
    for _ in range(80):
        s = 0.5 * (lo + hi)
        below = special.ndtr(b + s) - special.ndtr(b - s) < alpha
        lo, hi = np.where(below, s, lo), np.where(below, hi, s)
    g = np.append(0.5 * (lo + hi) - b, stats.norm.ppf(alpha))
    return t, g


def _ncx2_1dof_quantile(alpha, nc):
    """alpha-quantile of the noncentral chi2 with 1 degree of freedom and noncentrality ``nc``
    (array), by interpolation in a table built once per alpha (:func:`_ncx2_1dof_quantile_table`).
    Matches ``scipy.stats.ncx2.ppf(alpha, 1, nc)`` to ~1e-9 relative, at a small fraction of its
    cost."""
    if alpha not in _ncx2_tables:
        _ncx2_tables[alpha] = _ncx2_1dof_quantile_table(alpha)
    t_nodes, g_nodes = _ncx2_tables[alpha]
    b = np.sqrt(np.asarray(nc, dtype=float))
    g = np.interp(b / (1.0 + b), t_nodes, g_nodes)
    return (b + g) ** 2
