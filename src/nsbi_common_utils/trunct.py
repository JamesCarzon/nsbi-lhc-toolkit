import numpy as np
from scipy import stats
from scipy.stats import rv_continuous


class _trunct_gen(rv_continuous):
    """Truncated Student's t distribution.

    Shape parameters
    ----------------
    a, b : float
        Absolute lower/upper truncation bounds (in the same units as the
        observations, *not* pre-standardised).
    df : float
        Degrees of freedom (> 0).
    mu : float
        Location of the underlying (un-truncated) t. Default 0.
    sigma : float
        Scale of the underlying (un-truncated) t (> 0). Default 1.

    Usage
    -----
    Freeze a distribution and draw from it::

        dist = trunct(a=0, b=10, df=3, mu=5, sigma=2)
        dist.pdf(x)
        dist.rvs(100)

    Notes
    -----
    ``mu`` and ``sigma`` are named differently from ``loc``/``scale`` to avoid
    clashing with ``rv_continuous``'s built-in transformation arguments.
    The base class loc and scale should remain at their defaults (0 and 1).
    """

    def _get_support(self, a, b, df, mu, sigma):
        return a, b

    def _argcheck(self, a, b, df, mu, sigma):
        return (a < b) & (df > 0) & (sigma > 0)

    def _norm(self, a, b, df, mu, sigma):
        return stats.t.cdf(b, df, loc=mu, scale=sigma) - stats.t.cdf(a, df, loc=mu, scale=sigma)

    def _pdf(self, x, a, b, df, mu, sigma):
        return stats.t.pdf(x, df, loc=mu, scale=sigma) / self._norm(a, b, df, mu, sigma)

    def _logpdf(self, x, a, b, df, mu, sigma):
        return stats.t.logpdf(x, df, loc=mu, scale=sigma) - np.log(self._norm(a, b, df, mu, sigma))

    def _cdf(self, x, a, b, df, mu, sigma):
        Fa = stats.t.cdf(a, df, loc=mu, scale=sigma)
        Z = self._norm(a, b, df, mu, sigma)
        return (stats.t.cdf(x, df, loc=mu, scale=sigma) - Fa) / Z

    def _ppf(self, q, a, b, df, mu, sigma):
        Fa = stats.t.cdf(a, df, loc=mu, scale=sigma)
        Z = self._norm(a, b, df, mu, sigma)
        return stats.t.ppf(Fa + q * Z, df, loc=mu, scale=sigma)

    def _stats(self, a, b, df, mu, sigma):
        fa = stats.t.pdf(a, df, loc=mu, scale=sigma)
        fb = stats.t.pdf(b, df, loc=mu, scale=sigma)
        Z = self._norm(a, b, df, mu, sigma)
        if df > 1:
            mean = mu + sigma * (df / (df - 1)) * (fa - fb) / Z
        else:
            mean = np.nan
        if df > 2:
            a_std = (a - mu) / sigma
            b_std = (b - mu) / sigma
            e_z2 = 1.0 + (df / (df - 1)) * (a_std * fa * sigma - b_std * fb * sigma) / (Z * sigma)
            var = sigma ** 2 * e_z2 - (mean - mu) ** 2
        else:
            var = np.nan
        return mean, var, np.nan, np.nan


trunct = _trunct_gen(name='trunct', shapes='a, b, df, mu, sigma')