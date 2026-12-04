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
:math:`-\\theta_j^2/2`) and 0 otherwise; :math:`D = 0` when the model was built with
``ConstrainNuisances: false``. The effective information for the parameter of interest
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
    if getattr(model, "constrain_nuisances", True):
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


# ---------------------------------------------------------------------------------------------------
# Asimov-width FTS cutoff (C_S; "New cutoff" note, Definitions 1.1.1, 2.0.1 and 2.0.2).
#
# For the tested mu0 with plug-in theta0 = (mu0, nu_hat(mu0)), the Asimov profile KL is
#   K(mu) = min_nu sum_b [lam_b(mu, nu) - n_b - n_b log(lam_b(mu, nu) / n_b)]  (+ 1/2 sum_j (nu_j - nu0_j)^2
#           over constrained parameters when the model keeps its Gaussian penalty, re-centred at theta0
#           so the Asimov likelihood peaks exactly at theta0),
# with n = lam(theta0) the Asimov counts, and the Asimov FTS is lam_fA = 2 log sum_k w_k exp(-K(mu_k)),
# with w the focus weights on the scan grid -- the same quadrature as the observed statistic
# (inference._to_test_statistic). The Asimov width s_A solves T_s(mu0; 0) = lam_fA, where
#   T_s(mu0; z) = 2 log int exp{z (mu - mu0)/s - (mu - mu0)^2/(2 s^2)} f(mu) dmu,
# and the cutoff is the alpha-quantile of T_{s_A}(mu0; Z), Z ~ N(0, 1), i.e. lam_fA + q_alpha(s_A) with
# q_alpha(s) the alpha-quantile of T_s(Z) - T_s(0).
#
# * Gaussian focus (trunct with df = inf): closed form. With c, w the focus location and scale,
#   d = mu0 - c, rho = s/w and delta = rho d / w, T_s(0) = log(s^2/(s^2+w^2)) - d^2/(s^2+w^2) and
#   q_alpha(s) = [chi2_1,alpha(delta^2) - delta^2] / (1 + rho^2), which gives eq. (1). Truncation of the
#   focus to [lo, hi] (its support intersected with the scan range) enters as the constant -2 log Z,
#   Z = P_{N(c, w^2)}([lo, hi]): lam_fA is matched to the untruncated T_s(0) after adding 2 log Z, and
#   the cutoff is eq. (1) minus 2 log Z.
# * Any other focus: T_s on the scan grid with the focus weights; s_A by bisection, and q_alpha from
#   the convexity of T_s(z) in z ({T_s(z) - T_s(0) <= t} is an interval [z1, z2], probability
#   Phi(z2) - Phi(z1)).
# ---------------------------------------------------------------------------------------------------

# Batch sizes are kept small so each step's working set stays in cache: with many worker processes
# per host, larger batches made C_S ~8x slower (memory-bandwidth bound; 2026-10-08 benchmark).
_ASIMOV_CHUNK = 512
_ASIMOV_STEPS = 0.5 ** np.arange(8)


def _asimov_kl_solver(model, poi_index, n_iter):
    """Compiled, batched K for (theta0, mu, lower, upper) -> (K, |last decrease|), cached on the model.
    Damped Newton in the non-POI parameters (Hessian eigenvalues replaced by their absolute values),
    picking the best of a ladder of step sizes, projected onto [lower, upper]."""
    key = ("_asymptotics_asimov_kl", poi_index, n_iter)
    cache = model.__dict__.setdefault("_asymptotics_asimov_cache", {})
    if key in cache:
        return cache[key]
    if model.channels_unbinned:
        raise NotImplementedError(
            f"The Asimov profile is only implemented for binned models; this model has unbinned "
            f"channels {model.channels_unbinned}.")
    hist = model._get_expected_hist
    n_par = len(model.list_parameters)
    free = np.array([i for i in range(n_par) if i != poi_index])
    constrained = jnp.asarray(free >= model.num_unconstrained_param, dtype=float)
    penalize = bool(getattr(model, "constrain_nuisances", True))
    steps = jnp.asarray(_ASIMOV_STEPS)

    def solve(theta0, mu, lower, upper):
        n = hist(theta0)
        safe_n = jnp.where(n > 0, n, 1.0)
        nu0 = theta0[free]

        def f(nu):
            lam = hist(theta0.at[free].set(nu).at[poi_index].set(mu))
            val = jnp.sum(lam - n - jnp.where(n > 0, n * jnp.log(lam / safe_n), 0.0))
            if penalize:
                val = val + 0.5 * jnp.sum(constrained * (nu - nu0) ** 2)
            return jnp.where(jnp.isfinite(val), val, jnp.inf)

        grad, hess = jax.grad(f), jax.hessian(f)

        def step(carry, _):
            nu, f_nu, _ = carry
            g, h = grad(nu), hess(nu)
            ev, vec = jnp.linalg.eigh(h)
            ev = jnp.maximum(jnp.abs(ev), 1e-12 * jnp.max(jnp.abs(ev)) + 1e-300)
            d = -vec @ ((vec.T @ g) / ev)
            d = jnp.where(jnp.all(jnp.isfinite(d)), d, 0.0)
            cands = jnp.clip(nu[None, :] + steps[:, None] * d[None, :], lower, upper)
            f_c = jax.vmap(f)(cands)
            f_c = jnp.where(jnp.isnan(f_c), jnp.inf, f_c)
            j = jnp.argmin(f_c)
            better = f_c[j] < f_nu
            return (jnp.where(better, cands[j], nu), jnp.where(better, f_c[j], f_nu),
                    jnp.where(better, f_nu - f_c[j], 0.0)), None

        start = jnp.clip(nu0, lower, upper)
        (nu, f_nu, last), _ = jax.lax.scan(step, (start, f(start), jnp.inf), None, length=n_iter)
        return f_nu, last

    cache[key] = (jax.jit(jax.vmap(solve)), free)
    return cache[key]


def asimov_profile_kl(model, theta0, mu_nodes, poi_index, bounds=None, n_iter=8, n_iter_retry=30,
                      retry_tol=1e-9):
    """Asimov profile KL K_i(mu_k) of a binned model, in log L units, for each plug-in point
    ``theta0[i]`` (Asimov counts lam(theta0[i])) at every ``mu_nodes[k]``.

    Parameters
    ----------
    model : sbi_parametric_model
        Binned-only model. Its ``constrain_nuisances`` decides whether the (re-centred) Gaussian penalty
        on the constrained parameters is included.
    theta0 : array-like, shape (N, P)
        Plug-in points (mu0_i, nu_hat(mu0_i)), ordered as ``model.list_parameters``.
    mu_nodes : array-like, shape (M,)
        Values of the parameter of interest at which to profile.
    poi_index : int
    bounds : dict[str, tuple[float, float]] or None
        Optional ``{parameter name: (lo, hi)}`` limits on the profiled parameters (e.g. the scans'
        SCAN_BOUNDS, so the Asimov profile is restricted like the observed one).
    n_iter, n_iter_retry, retry_tol : int, int, float
        Newton iterations per point (they start at theta0's nuisances, which is usually within a few
        iterations of the solution); points whose last iteration still lowered K by more than
        ``retry_tol`` are redone with ``n_iter_retry`` iterations.

    Returns
    -------
    K : np.ndarray, shape (N, M)
        0 where mu_k = mu0_i (up to rounding), >= 0 elsewhere.
    last_decrease : np.ndarray, shape (N, M)
        Decrease of K in the final iteration (a convergence diagnostic; ~0 when converged).
    """
    theta0 = np.atleast_2d(np.asarray(theta0, dtype=float))
    mu_nodes = np.asarray(mu_nodes, dtype=float)
    solver, free = _asimov_kl_solver(model, poi_index, n_iter)
    names = np.asarray(model.list_parameters)[free]
    lower = np.array([(bounds or {}).get(name, (-np.inf, np.inf))[0] for name in names], dtype=float)
    upper = np.array([(bounds or {}).get(name, (-np.inf, np.inf))[1] for name in names], dtype=float)

    n, m = len(theta0), len(mu_nodes)
    i_idx, k_idx = np.divmod(np.arange(n * m), m)
    K = np.empty(n * m)
    last = np.empty(n * m)

    def run(solver, pairs):
        for start in range(0, len(pairs), _ASIMOV_CHUNK):
            sel = pairs[start:start + _ASIMOV_CHUNK]
            pad = np.concatenate([sel, np.full(_ASIMOV_CHUNK - len(sel), sel[-1])])  # fixed shape: no retrace
            k_val, l_val = solver(jnp.asarray(theta0[i_idx[pad]]), jnp.asarray(mu_nodes[k_idx[pad]]),
                                  jnp.broadcast_to(jnp.asarray(lower), (len(pad), len(lower))),
                                  jnp.broadcast_to(jnp.asarray(upper), (len(pad), len(upper))))
            K[sel] = np.asarray(k_val)[:len(sel)]
            last[sel] = np.asarray(l_val)[:len(sel)]

    run(solver, np.arange(n * m))
    retry = np.flatnonzero(last > retry_tol)
    if len(retry):
        run(_asimov_kl_solver(model, poi_index, n_iter_retry)[0], retry)
    return np.maximum(K, 0.0).reshape(n, m), last.reshape(n, m)


def focus_log_weights(focus, grid):
    """log of the normalised focus weights on ``grid``, as in inference._to_test_statistic
    (focus.pdf(grid) * dx, normalised to sum to one; dx cancels)."""
    w = focus.pdf(np.asarray(grid, dtype=float))
    with np.errstate(divide="ignore"):
        return np.log(w / w.sum())


def asimov_fts(K, log_w):
    """Asimov FTS lam_fA_i = 2 log sum_k w_k exp(-K_ik). K: (N, M); log_w: (M,)."""
    return 2.0 * special.logsumexp(log_w[None, :] - K, axis=1)


def _is_gaussian_focus(focus):
    return np.isinf(focus.kwds.get("df", np.nan))


def _gaussian_truncation_log_mass(focus, grid):
    """log Z, Z = P_{N(c, w^2)}([lo, hi]) with [lo, hi] the focus support intersected with the grid range."""
    c, w = focus.kwds["mu"], focus.kwds["sigma"]
    lo, hi = max(focus.kwds["a"], np.min(grid)), min(focus.kwds["b"], np.max(grid))
    return float(np.log(special.ndtr((hi - c) / w) - special.ndtr((lo - c) / w)))


def _bisect_increasing(fun, target, lo, hi, n_iter=80):
    """Vectorised bisection in log s for increasing ``fun`` (s -> array): the s in [lo, hi] with
    fun(s) = target. Points outside the bracket are clipped to its ends."""
    log_lo, log_hi = np.log(lo), np.log(hi)
    for _ in range(n_iter):
        mid = 0.5 * (log_lo + log_hi)
        below = fun(np.exp(mid)) < target
        log_lo, log_hi = np.where(below, mid, log_lo), np.where(below, log_hi, mid)
    return np.exp(0.5 * (log_lo + log_hi))


def asimov_width_gaussian(lam_fA, mu0, focus, grid, s_lo, s_hi):
    """Asimov width for a Gaussian (df = inf) trunct focus: solves
    log(s^2/(s^2+w^2)) - d^2/(s^2+w^2) = lam_fA + 2 log Z."""
    c, w = focus.kwds["mu"], focus.kwds["sigma"]
    d2 = (np.asarray(mu0, dtype=float) - c) ** 2
    target = np.asarray(lam_fA, dtype=float) + 2.0 * _gaussian_truncation_log_mass(focus, grid)
    return _bisect_increasing(lambda s: np.log(s ** 2 / (s ** 2 + w ** 2)) - d2 / (s ** 2 + w ** 2),
                              target, s_lo, s_hi)


def _grid_t0(x, log_w, s):
    """T_s(mu0; 0) on the grid: 2 log sum_k w_k exp(-x_k^2 / (2 s^2)). x: (N, M), s: (N,)."""
    return 2.0 * special.logsumexp(log_w[None, :] - x ** 2 / (2.0 * s[:, None] ** 2), axis=1)


def asimov_width(lam_fA, mu0, focus, grid, s_lo, s_hi):
    """Asimov width for any focus: solves T_s(mu0; 0) = lam_fA with T_s on the scan grid and the
    focus weights of the observed statistic."""
    grid = np.asarray(grid, dtype=float)
    x = grid[None, :] - np.asarray(mu0, dtype=float)[:, None]
    log_w = focus_log_weights(focus, grid)
    return _bisect_increasing(lambda s: _grid_t0(x, log_w, s), np.asarray(lam_fA, dtype=float), s_lo, s_hi)


def fts_cutoff_asimov_gaussian(alpha, s_A, mu0, focus, grid):
    """C_S for a Gaussian (df = inf) trunct focus: eq. (1) at the Asimov width, minus 2 log Z (focus
    truncation). Reuses fts_cutoff_gaussian_product, which is eq. (1) with s = J_e^{-1/2}."""
    c, w = focus.kwds["mu"], focus.kwds["sigma"]
    return (fts_cutoff_gaussian_product(alpha, -2.0 * np.log(s_A), mu0, c, w ** 2)
            - 2.0 * _gaussian_truncation_log_mass(focus, grid))


_TS_Z = np.linspace(-9.0, 9.0, 721)
_TS_CHUNK = 1


def _grid_ts_increment(x, log_w, s):
    """h(z) = T_s(mu0; z) - T_s(mu0; 0) on the z grid _TS_Z, for every row of x. Returns (N, len(_TS_Z))."""
    out = np.empty((len(x), len(_TS_Z)))
    for start in range(0, len(x), _TS_CHUNK):
        xs, ss = x[start:start + _TS_CHUNK], s[start:start + _TS_CHUNK]
        base = log_w[None, :] - xs ** 2 / (2.0 * ss[:, None] ** 2)              # (n, M)
        a = xs / ss[:, None]                                                       # (n, M)
        lse = special.logsumexp(base[:, None, :] + _TS_Z[None, :, None] * a[:, None, :], axis=2)
        out[start:start + _TS_CHUNK] = 2.0 * (lse - special.logsumexp(base, axis=1)[:, None])
    return out


def _convex_sublevel_probability(h, t):
    """P(h(Z) <= t), Z ~ N(0, 1), for rows h of a convex function sampled on _TS_Z (linear
    interpolation of the two crossings)."""
    nz = h.shape[1]
    idx = np.arange(nz)
    i_min = np.argmin(h, axis=1)
    rows = np.arange(len(h))
    dz = _TS_Z[1] - _TS_Z[0]
    above = h > t[:, None]
    # Left crossing: first sublevel index jl (h decreasing to the left of the minimum).
    jl = np.sum(above & (idx[None, :] < i_min[:, None]), axis=1)
    jl_prev = np.maximum(jl - 1, 0)
    hl0, hl1 = h[rows, jl_prev], h[rows, jl]
    z1 = np.where(jl == 0, _TS_Z[0],
                  _TS_Z[jl_prev] + (t - hl0) / np.where(hl1 != hl0, hl1 - hl0, -1.0) * dz)
    # Right crossing: last sublevel index jr.
    jr = nz - 1 - np.sum(above & (idx[None, :] > i_min[:, None]), axis=1)
    jr_next = np.minimum(jr + 1, nz - 1)
    hr0, hr1 = h[rows, jr], h[rows, jr_next]
    z2 = np.where(jr == nz - 1, _TS_Z[-1],
                  _TS_Z[jr] + (t - hr0) / np.where(hr1 != hr0, hr1 - hr0, 1.0) * dz)
    return special.ndtr(z2) - special.ndtr(z1)


def _ts_quantile(alpha, h, n_iter=60):
    """alpha-quantile of h(Z), Z ~ N(0, 1), per row, by bisection on the threshold."""
    lo = np.min(h, axis=1)
    hi = np.maximum(h[:, 0], h[:, -1])  # sublevel set then spans the whole z grid (P ~ 1); the larger
                                         # edge, since the minimum can lie beyond the grid (far mu0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        below = _convex_sublevel_probability(h, mid) < alpha
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def fts_cutoffs_asimov(model, theta0, grid, statistics, alphas, poi_index, bounds=None,
                       gaussian_closed_form=True, return_details=False):
    """Asimov-width cutoffs C_S of every statistic at every confidence level.

    Parameters
    ----------
    model : sbi_parametric_model
        Binned-only model.
    theta0 : array-like, shape (N, P)
        Plug-in points (mu0_i, nu_hat(mu0_i)) -- the restricted MLE at each tested mu0_i of the
        observed data (or the truth, for the estimate at theta_0).
    grid : array-like, shape (M,)
        Scan grid of the observed statistic: the quadrature nodes for K and the focus integrals.
    statistics : dict[str, frozen trunct or None]
        ``None`` (LRS) gets the Wilks cutoff; a df = inf focus the closed form; any other the general
        Definition 2.0.1 cutoff.
    alphas : iterable of float
        Confidence levels (coverage probabilities).
    poi_index : int
    bounds : dict or None
        Limits on the profiled parameters (see :func:`asimov_profile_kl`).
    gaussian_closed_form : bool
        True (default): a df = inf focus uses the closed form, eq. (1) with the -2 log Z truncation
        constant. False: it uses the general grid computation, which is exact for the truncated focus;
        the two differ only when the likelihood reaches the focus/scan edge (e.g. ~0.04 at 1 sigma and
        ~0.15 at 2 sigma for mu0 = -0.5, s_A = 0.2, focus N(1, 1) on [-1, 5]).
    return_details : bool
        Also return ``{name: {"s_A", "lam_fA"}}`` and ``{"s_F", "K_last_decrease_max"}``.

    Returns
    -------
    dict[float, dict[str, np.ndarray]]
        ``{alpha: {name: cutoff at each theta0 row}}``.
    """
    theta0 = np.atleast_2d(np.asarray(theta0, dtype=float))
    grid = np.asarray(grid, dtype=float)
    alphas = [float(a) for a in alphas]
    mu0 = theta0[:, poi_index]
    out = {a: {} for a in alphas}
    details = {}

    fts = {name: f for name, f in statistics.items() if f is not None}
    for name, f in statistics.items():
        if f is None:
            for a in alphas:
                out[a][name] = np.full(len(theta0), wilks_cutoff(a))
    extra = {}
    if fts:
        s_F = np.exp(-0.5 * np.log(effective_information(expected_information(model, theta0), poi_index)))
        K, last = asimov_profile_kl(model, theta0, grid, poi_index, bounds=bounds)
        s_lo, s_hi = s_F / 50.0, s_F * 50.0
        x = grid[None, :] - mu0[:, None]
        extra = {"s_F": s_F, "K_last_decrease_max": float(np.max(last))}
        for name, f in fts.items():
            log_w = focus_log_weights(f, grid)
            lam_fA = asimov_fts(K, log_w)
            if gaussian_closed_form and _is_gaussian_focus(f):
                s_A = asimov_width_gaussian(lam_fA, mu0, f, grid, s_lo, s_hi)
                for a in alphas:
                    out[a][name] = fts_cutoff_asimov_gaussian(a, s_A, mu0, f, grid)
            else:
                s_A = _bisect_increasing(lambda s: _grid_t0(x, log_w, s), lam_fA, s_lo, s_hi)
                h = _grid_ts_increment(x, log_w, s_A)
                for a in alphas:
                    out[a][name] = lam_fA + _ts_quantile(a, h)
            details[name] = {"s_A": s_A, "lam_fA": lam_fA}
    return (out, details, extra) if return_details else out
