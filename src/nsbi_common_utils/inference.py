from __future__ import annotations

import numpy as np
import os
import warnings
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

from sklearn.model_selection import train_test_split
from scipy.stats._distn_infrastructure import rv_continuous_frozen
import matplotlib.pyplot as plt
from iminuit import Minuit

def plot_NLL_scans(parameter_label: str,
                   list_scan_points: list[list[float]],
                   list_nll_values: list[list[float]],
                   list_labels: list[str],
                   list_linestyles: list[str],
                   list_colors: list[str],
                   ax: plt.Axes | None = None):
    """
    Plot one or more NLL profile scan curves on a single axes.

    Draws each scan as a line on a shared axes, adds horizontal
    reference lines at :math:`\\Delta NLL = 1, 4, 9` corresponding to
    the :math:`1\\sigma`, :math:`2\\sigma`, and :math:`3\\sigma`
    confidence intervals, and annotates them accordingly.

    Parameters
    ----------
    parameter_label : str
        LaTeX-formatted label for the x-axis, e.g. ``r"$\\mu$"``.
        If an empty string is passed the raw ``parameter_name``
        variable is used as a fallback (note: ``parameter_name`` must
        be defined in the calling scope in that case).

    list_scan_points : list of list of float
        Scan point coordinates for each curve. Each inner list must
        have the same length as the corresponding entry in
        ``list_nll_values``. Typically the first return value of
        :meth:`inference.perform_profile_scan`.

    list_nll_values : list of list of float
        :math:`\\Delta NLL` values for each curve, evaluated at the
        corresponding scan points. Values should already be
        minimum-subtracted (i.e. the minimum of each curve sits at 0).

    list_labels : list of str
        Legend labels for each curve, e.g.
        ``["Stat + Syst", "Stat Only"]``.

    list_linestyles : list of str
        Matplotlib linestyle strings for each curve,
        e.g. ``["solid", "dashed"]``.

    list_colors : list of str
        Matplotlib colour strings for each curve,
        e.g. ``["black", "red"]``.

    ax : matplotlib.axes.Axes or None, optional
        Axes object to draw on. If ``None`` (default), a new figure
        and axes are created internally. Pass an existing axes to
        embed the plot in a larger figure layout.

    Notes
    -----
    * All lists (``list_scan_points``, ``list_nll_values``,
      ``list_labels``, ``list_linestyles``, ``list_colors``) must have
      the same length; no length validation is performed.
    * The y-axis lower limit is fixed at ``0.0``; there is no upper
      limit set, so matplotlib will auto-scale to the data.
    * Reference lines at :math:`\\Delta NLL = 1, 4, 9` assume that
      the profile likelihood ratio test statistic
      :math:`t_\\mu = -2\\Delta\\ln L` is used, so confidence
      intervals are valid under Wilks' theorem.
    * If ``ax`` is ``None`` the created figure is not returned; call
      ``plt.savefig`` or ``plt.show`` after this function if needed.

    Examples
    --------
    .. code-block:: python

        scan_pts, nll_vals = fitter.perform_profile_scan("mu", (0.0, 3.0))
        plot_NLL_scans(
            parameter_label=r"$\\mu$",
            list_scan_points=[scan_pts],
            list_nll_values=[nll_vals],
            list_labels=["Stat + Syst"],
            list_linestyles=["solid"],
            list_colors=["black"]
        )
        plt.show()

    See Also
    --------
    inference.perform_profile_scan : Produces the scan arrays consumed
        by this function.
    """
    if ax is None:
        fig, ax = plt.subplots()

    for count in range(len(list_labels)):

        ax.plot(
            list_scan_points[count],
            list_nll_values[count],
            linestyle=list_linestyles[count],
            label=list_labels[count],
            color=list_colors[count])
        ax.legend()
        
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(parameter_label or parameter_name)
    ax.set_ylabel(r"$t_\mu$")
    ax.axhline(y=1.0, color='gray', linestyle='dotted', alpha=0.5)
    ax.text(1.0, 1.02, r"$1\sigma$          ", transform=ax.get_yaxis_transform(), ha='right', va='bottom', color='gray', fontsize=9)

    ax.axhline(y=4.0, color='gray', linestyle='dotted', alpha=0.5)
    ax.text(1.0, 4.02, r"$2\sigma$          ", transform=ax.get_yaxis_transform(), ha='right', va='bottom', color='gray', fontsize=9)

    ax.axhline(y=9.0, color='gray', linestyle='dotted', alpha=0.5)
    ax.text(1.0, 9.02, r"$3\sigma$          ", transform=ax.get_yaxis_transform(), ha='right', va='bottom', color='gray', fontsize=9)


    
class inference:
    def __init__(self,
             model_nll,
             initial_values: list[float],
             list_parameters: list[str],
             num_unconstrained_params: int,
             model_grad=None):
        """
        Initialise the inference engine around a callable NLL function.

        Parameters
        ----------
        model_nll : callable
            A scalar-valued function representing the negative
            log-likelihood to minimise. The signature must be compatible
            with iminuit's expectation: either a single array argument
            (used here via ``Minuit(f, values, name=names)``) or explicit
            keyword arguments. The function must return a scalar NLL value.
            JAX-compiled functions are supported and recommended for
            performance.

        initial_values : list of float or jnp.ndarray, shape (n_params,)
            Starting values for all parameters passed to MIGRAD. The order
            must match ``list_parameters`` exactly. Typically obtained from
            :meth:`sbi_parametric_model.get_model_parameters`.

        list_parameters : list of str
            Names of all parameters in the model, in the same order as
            ``initial_values``. The parameter of interest (POI) is expected
            at index ``0``, followed by unconstrained norm factors, then
            constrained nuisance parameters.

        num_unconstrained_params : int
            Number of leading parameters (starting from index ``0``) that
            are treated as unconstrained (i.e. parameters of interest and
            free norm factors with no Gaussian penalty). Parameters from
            index ``num_unconstrained_params`` onwards are treated as
            constrained nuisance parameters and will be fixed when
            constructing a stat-only NLL curve in
            :meth:`perform_profile_scan`.

        model_grad : callable or None, optional
            A function that returns the gradient of the NLL with respect to
            all parameters.  Signature: ``model_grad(param_array) -> ndarray``.
            If provided, iminuit uses analytical gradients instead of
            finite-difference approximations, reducing the number of NLL
            evaluations by a factor of ~(n_params + 1).

        Notes
        -----
        * ``pulls_global_fit`` is initialised to ``None`` and populated
          only after :meth:`perform_fit` is called. Methods that depend on
          global-fit values (e.g. ``doStatOnly=True`` in
          :meth:`perform_profile_scan`) will raise a ``RuntimeError`` if
          called before :meth:`perform_fit`.

        See Also
        --------
        perform_fit : Run the global MIGRAD minimisation.
        perform_profile_scan : Compute a profiled NLL scan over one parameter.
        """

        self.model_nll                      = model_nll
        self.initial_values                 = initial_values
        self.list_parameters                = list_parameters
        self.num_unconstrained_params       = num_unconstrained_params
        self.model_grad                     = model_grad
        self.pulls_global_fit               = None
        self.last_minuit                    = None

    def perform_fit(self,
                    fit_strategy=2,
                    freeze_params=[],
                    bounds=None):
        """
        Run MIGRAD and store best-fit parameter values.

        Parameters
        ----------
        fit_strategy : int
            Minuit strategy (0 = fast, 1 = default, 2 = robust).
        freeze_params : list[str] | None
            List of parameter names to fix during the global fit.
        bounds : dict[str, tuple[float, float]] or None
            Optional ``{name: (lo, hi)}`` limits applied via ``m.limits``
            before running MIGRAD. Default ``None`` (unbounded, identical to
            prior behavior for every existing caller) -- opt-in only, for
            callers where an unbounded fit is known to occasionally wander
            into a degenerate region of parameter space for particular data
            (e.g. an unbinned NSBI likelihood evaluated near a training
            domain boundary) and needs a hard wall to stay well-behaved.
            Mirrors the ``bounds`` parameter :meth:`perform_profile_scan`/
            :meth:`_scan_with_rmle` already accept for the same reason.

        Notes
        -----
        After a successful fit, ``self.pulls_global_fit`` is set to a
        :class:`numpy.ndarray` of best-fit values. This is required
        before calling :meth:`perform_profile_scan` with
        ``doStatOnly=True``.
        """

        # Instantiate the iminuit object
        m = Minuit(self.model_nll,
                    self.initial_values,
                    grad=self.model_grad,
                    name=tuple(self.list_parameters))

        m.errordef = Minuit.LEAST_SQUARES
        strategy = fit_strategy

        if bounds:
            for name, (lo, hi) in bounds.items():
                m.limits[name] = (lo, hi)

        # Freeze parameters in freeze_params list to initial values
        if len(freeze_params)>=1:
            for param in freeze_params:
                m.fixed[param] = True

        m.strategy = strategy

        # Run the fit with MIGRAD
        mg = m.migrad()

        # Store best-fit values in parameter order
        self.pulls_global_fit = np.array(m.values)

        # Keep the fitted Minuit object itself available (e.g. for
        # m.mncontour(...) 2D confidence regions), not just its values.
        self.last_minuit = m

        # Displays results of the global fit
        print(f'fit: \n {mg}')
    
    def _to_test_statistic(self, scan_points, NLL_value_raw, focus_function):
        """
        Convert a raw (``subtract_min=False``) :meth:`~iminuit.Minuit.mnprofile`
        scan into a test statistic.

        ``focus_function=None`` -> LRS: subtract the scan's own minimum (the
        usual profile likelihood ratio, referenced to the best fit found on
        this grid).

        ``focus_function=<frozen scipy dist>`` -> FTS: subtract a
        focus-weighted marginal-likelihood denominator, computed as a Riemann
        sum over the SAME grid points already scanned for the numerator
        (``weight_i = focus.pdf(x_i) * mean grid spacing``) -- no additional
        Minuit evaluations. Assumes ``scan_points`` is (approximately)
        evenly spaced, as produced by ``np.linspace``-style grids.

        Parameters
        ----------
        scan_points : array-like
            Parameter values the NLL was profiled at.
        NLL_value_raw : array-like
            Profiled NLL values at ``scan_points``, NOT minimum-subtracted.
        focus_function : rv_continuous_frozen or None
            Focus distribution over the scanned parameter. ``None`` selects
            LRS.

        Returns
        -------
        np.ndarray
            Test statistic values aligned with ``scan_points``.
        """
        NLL_value_raw = np.asarray(NLL_value_raw)
        if focus_function is None:
            return NLL_value_raw - NLL_value_raw.min()  # LRS

        scan_points = np.asarray(scan_points)
        log_L = -0.5 * NLL_value_raw

        diffs = np.diff(scan_points)
        dx = float(diffs.mean()) if diffs.size > 0 else 1.0
        weights = focus_function.pdf(scan_points) * dx
        weights /= weights.sum()

        finite = np.isfinite(log_L)
        if not finite.any():
            denom_NLL_scale = np.inf
        else:
            log_shift = log_L[finite].max()
            integral = np.sum(weights[finite] * np.exp(log_L[finite] - log_shift))
            denom_NLL_scale = (
                -2.0 * (np.log(integral) + log_shift) if integral > 0 else np.inf
            )
        return NLL_value_raw - denom_NLL_scale

    def _scan_with_rmle(self, parameter_name, scan_points, seed_values, fit_strategy,
                         freeze_params_all, bounds=None):
        """
        Run one MIGRAD fit per value in ``scan_points``: fix ``parameter_name``
        to that value (plus everything in ``freeze_params_all``), float
        everything else, starting from ``seed_values``.

        This is exactly what :meth:`~iminuit.Minuit.mnprofile` does
        internally at each grid point -- reimplemented manually (instead of
        calling ``mnprofile``) so the argmin parameter vector (the
        restricted MLE) at each point can also be captured, not just the
        resulting NLL. Avoids a second, redundant pass of fits when both the
        profiled NLL and the restricted MLE are needed (see
        :meth:`perform_profile_scan`'s ``return_rmle``).

        Note: unlike ``mnprofile``, this does not retry non-converged points
        with ``iterate``/``use_simplex`` heuristics -- a single ``migrad()``
        call per point.

        Parameters
        ----------
        parameter_name : str
            Parameter to fix at each ``scan_points`` value.
        scan_points : array-like
            Values to fix ``parameter_name`` at.
        seed_values : array-like, shape (n_params,)
            Starting parameter vector for every fit in the loop (only the
            ``parameter_name`` entry is overridden per point).
        fit_strategy : int
            Minuit strategy for every fit.
        freeze_params_all : list[str]
            Additional parameter names to fix (on top of ``parameter_name``)
            for every fit.
        bounds : dict[str, tuple[float, float]] or None
            Optional ``{name: (lo, hi)}`` limits applied via ``m_i.limits``
            before each fit. Default ``None`` (unbounded, the historical
            behavior) -- opt-in only, for callers that need the restricted
            MLE to stay inside a trusted region (e.g. matching a downstream
            model's training domain).

        Returns
        -------
        NLL_raw : np.ndarray, shape (len(scan_points),)
            Profiled NLL at each scan point (not minimum-subtracted).
        restricted_mle : dict[str, np.ndarray]
            ``{parameter_name: array_aligned_with_scan_points}`` -- the
            fitted value of every parameter (including the fixed one,
            trivially) at each scan point.
        """
        idx = self.list_parameters.index(parameter_name)
        n = len(scan_points)
        NLL_raw = np.empty(n)
        restricted_mle = {name: np.empty(n) for name in self.list_parameters}

        for i, val in enumerate(scan_points):
            init = np.array(seed_values, dtype=float, copy=True)
            init[idx] = val

            m_i = Minuit(self.model_nll, init, grad=self.model_grad,
                         name=tuple(self.list_parameters))
            m_i.errordef = Minuit.LEAST_SQUARES
            m_i.strategy = fit_strategy
            m_i.fixed[parameter_name] = True
            if bounds:
                for name, (lo, hi) in bounds.items():
                    m_i.limits[name] = (lo, hi)
            for p in freeze_params_all:
                m_i.fixed[p] = True
            m_i.migrad()

            if not m_i.valid:
                warnings.warn(f"Restricted fit did not converge at {parameter_name}={val}")

            NLL_raw[i] = m_i.fval
            for name, v in zip(self.list_parameters, m_i.values):
                restricted_mle[name][i] = v

        return NLL_raw, restricted_mle

    def perform_profile_scan(self,
                      parameter_name: str = '',
                      bound_range: tuple[float] = (0.0, 3.0),
                      grid: 'list[float] | None' = None,
                      fit_strategy: int = 2,
                      freeze_params: list[str] =[],
                      doStatOnly: bool = False,
                      isConstrainedNP: bool = False,
                      focus_function: 'rv_continuous_frozen | None' = None,
                      nullHypothesis: 'float | None' = None,
                      return_rmle: bool = False,
                      bounds: 'dict[str, tuple[float, float]] | None' = None,
                      size: int = 100) -> tuple[list[float]]:
        """
        Profile the NLL along `parameter_name` and compute a test statistic.

        Parameters
        ----------
        parameter_name : str
            Name of the parameter to scan (must be in `list_parameters`).
        bound_range : (float, float)
            Scan bounds for profile fit. Ignored if `grid` is given.
        grid : array-like or None
            Explicit parameter values to scan at, overriding `bound_range`/
            `size` (passed straight to `mnprofile(grid=...)`). Useful for
            evaluating many scans (e.g. across toys) on an identical grid,
            and is the grid FTS's Riemann-sum denominator integrates over.
        fit_strategy : int
            Minuit strategy for the profile scans.
        freeze_params : list[str] | None
            Parameters to fix for both scans (Stat+Syst and StatOnly).
        doStatOnly : bool
            If True, also produce a "Stat Only" curve by fixing nuisance params
            (those after `num_unconstrained_params`) at their global-fit values.
        isConstrainedNP : bool
            If True, change the y-axis label to t_alpha; else use t_mu.
        focus_function : rv_continuous_frozen or None
            If None (default), the returned test statistic is LRS (the
            standard profile likelihood ratio). If a frozen scipy
            distribution is given, the returned test statistic is FTS
            instead: the profiled NLL minus a focus-weighted marginal
            likelihood denominator, computed as a Riemann sum over the same
            scan grid (see :meth:`_to_test_statistic`).
        nullHypothesis : float or None
            If given, the full scan is still computed internally (FTS's
            Riemann-sum denominator needs the whole grid regardless), but
            only the `(scan_point, test_statistic_value)` closest to
            `nullHypothesis` is returned instead of the full arrays.
        return_rmle : bool
            If True, also return the restricted MLE (the fitted value of
            every parameter, profiled at each scan point) alongside the NLL
            values -- see :meth:`_scan_with_rmle`. Default False preserves
            the original 2-tuple (or 4-tuple with ``doStatOnly``) return
            signature exactly.
        bounds : dict[str, tuple[float, float]] or None
            Optional ``{name: (lo, hi)}`` limits applied to every restricted
            fit in the scan (both the main and ``doStatOnly`` branches) --
            see :meth:`_scan_with_rmle`. Default ``None`` (unbounded,
            identical to prior behavior for every existing caller).
        size : int
            Number of scan points. Ignored if `grid` is given.

        Returns
        -------
        scan_points : array-like or float
            Parameter values at which the NLL was evaluated, or a single
            value if `nullHypothesis` is given.
        NLL_value : array-like or float
            Test statistic values (LRS or FTS depending on `focus_function`),
            or a single value if `nullHypothesis` is given.
        restricted_mle : dict[str, array-like or float], optional
            Returned only when ``return_rmle=True``, immediately after
            ``NLL_value``. ``{parameter_name: value(s) at each scan point}``
            (or scalar values if `nullHypothesis` is given).
        scan_points_StatOnly : array-like or float, optional
            Returned only when ``doStatOnly=True``. Scan points for the
            stat-only curve.
        NLL_value_StatOnly : array-like or float, optional
            Returned only when ``doStatOnly=True``. Test statistic values
            for the stat-only curve.
        restricted_mle_StatOnly : dict[str, array-like or float], optional
            Returned only when both ``doStatOnly=True`` and
            ``return_rmle=True``.

        Raises
        ------
        RuntimeError
            If ``doStatOnly=True`` but :meth:`perform_fit` has not been
            called yet.
        """

        scan_points = np.asarray(grid) if grid is not None else np.linspace(bound_range[0], bound_range[1], size)
        NLL_value_raw, restricted_mle = self._scan_with_rmle(
            parameter_name, scan_points, self.initial_values, fit_strategy, freeze_params, bounds)

        NLL_value = self._to_test_statistic(scan_points, NLL_value_raw, focus_function)

        if nullHypothesis is not None:
            idx = int(np.argmin(np.abs(scan_points - nullHypothesis)))
            scan_points_out, NLL_value_out = scan_points[idx], NLL_value[idx]
            restricted_mle_out = {name: arr[idx] for name, arr in restricted_mle.items()}
        else:
            scan_points_out, NLL_value_out = scan_points, NLL_value
            restricted_mle_out = restricted_mle

        # Optionally plot a stat-only NLL curve
        if doStatOnly:
            if self.pulls_global_fit is None:
                raise RuntimeError(
                    "perform_fit() must be called before doStatOnly=True, "
                    "so nuisance parameters can be fixed at their global-fit values."
                )

            # Additionally fix nuisance parameters (constrained NPs), and
            # seed at the global-fit pulls so fixed params sit at the best-fit point
            freeze_params_StatOnly = list(freeze_params) + list(self.list_parameters[self.num_unconstrained_params:])
            scan_points_StatOnly = np.asarray(grid) if grid is not None else np.linspace(bound_range[0], bound_range[1], size)
            NLL_value_StatOnly_raw, restricted_mle_StatOnly = self._scan_with_rmle(
                parameter_name, scan_points_StatOnly, self.pulls_global_fit, fit_strategy,
                freeze_params_StatOnly, bounds)

            NLL_value_StatOnly = self._to_test_statistic(
                scan_points_StatOnly, NLL_value_StatOnly_raw, focus_function)

            if nullHypothesis is not None:
                idx = int(np.argmin(np.abs(scan_points_StatOnly - nullHypothesis)))
                scan_points_StatOnly_out = scan_points_StatOnly[idx]
                NLL_value_StatOnly_out = NLL_value_StatOnly[idx]
                restricted_mle_StatOnly_out = {name: arr[idx] for name, arr in restricted_mle_StatOnly.items()}
            else:
                scan_points_StatOnly_out, NLL_value_StatOnly_out = scan_points_StatOnly, NLL_value_StatOnly
                restricted_mle_StatOnly_out = restricted_mle_StatOnly

            base = (scan_points_out, NLL_value_out) + ((restricted_mle_out,) if return_rmle else ())
            stat_only = (scan_points_StatOnly_out, NLL_value_StatOnly_out) + \
                        ((restricted_mle_StatOnly_out,) if return_rmle else ())
            return base + stat_only

        else:
            return (scan_points_out, NLL_value_out) + ((restricted_mle_out,) if return_rmle else ())

    def perform_multi_profile_scan(self,
                      parameter_name: str = '',
                      bound_range: tuple[float] = (0.0, 3.0),
                      grid: 'list[float] | None' = None,
                      fit_strategy: int = 2,
                      freeze_params: list[str] = [],
                      doStatOnly: bool = False,
                      isConstrainedNP: bool = False,
                      statistics: 'dict[str, rv_continuous_frozen | None] | None' = None,
                      nullHypothesis: 'float | None' = None,
                      return_rmle: bool = False,
                      bounds: 'dict[str, tuple[float, float]] | None' = None,
                      size: int = 100) -> tuple:
        """
        Like :meth:`perform_profile_scan`, but computes the restricted-MLE
        scan ONCE (:meth:`_scan_with_rmle`) and derives every named test
        statistic in ``statistics`` from that single pass via
        :meth:`_to_test_statistic`, instead of re-running the full MIGRAD
        scan once per statistic. LRS and every FTS variant share the
        identical restricted fits and only differ in the cheap
        focus-weighted post-processing, so this is strictly cheaper than
        calling :meth:`perform_profile_scan` once per named statistic while
        being numerically identical to doing so.

        Parameters
        ----------
        statistics : dict[str, rv_continuous_frozen | None] or None
            ``{name: focus_function_or_None}`` -- ``None`` selects LRS for
            that name, a frozen scipy distribution selects FTS. Defaults to
            ``{"LRS": None}`` if not given.
        (all other parameters match :meth:`perform_profile_scan` exactly)

        Returns
        -------
        scan_points : array-like or float
        test_statistics : dict[str, array-like or float]
            One entry per key in ``statistics``.
        restricted_mle : dict[str, array-like or float], optional
            Returned only when ``return_rmle=True``.
        scan_points_StatOnly, test_statistics_StatOnly, restricted_mle_StatOnly : optional
            Returned only when ``doStatOnly=True`` (mirrors
            :meth:`perform_profile_scan`'s StatOnly variants).
        """
        statistics = statistics or {"LRS": None}

        scan_points = np.asarray(grid) if grid is not None else np.linspace(bound_range[0], bound_range[1], size)
        NLL_value_raw, restricted_mle = self._scan_with_rmle(
            parameter_name, scan_points, self.initial_values, fit_strategy, freeze_params, bounds)

        test_statistics = {name: self._to_test_statistic(scan_points, NLL_value_raw, ff)
                            for name, ff in statistics.items()}

        if nullHypothesis is not None:
            idx = int(np.argmin(np.abs(scan_points - nullHypothesis)))
            scan_points_out = scan_points[idx]
            test_statistics_out = {name: arr[idx] for name, arr in test_statistics.items()}
            restricted_mle_out = {name: arr[idx] for name, arr in restricted_mle.items()}
        else:
            scan_points_out, test_statistics_out = scan_points, test_statistics
            restricted_mle_out = restricted_mle

        if doStatOnly:
            if self.pulls_global_fit is None:
                raise RuntimeError(
                    "perform_fit() must be called before doStatOnly=True, "
                    "so nuisance parameters can be fixed at their global-fit values."
                )

            freeze_params_StatOnly = list(freeze_params) + list(self.list_parameters[self.num_unconstrained_params:])
            scan_points_StatOnly = np.asarray(grid) if grid is not None else np.linspace(bound_range[0], bound_range[1], size)
            NLL_value_StatOnly_raw, restricted_mle_StatOnly = self._scan_with_rmle(
                parameter_name, scan_points_StatOnly, self.pulls_global_fit, fit_strategy,
                freeze_params_StatOnly, bounds)

            test_statistics_StatOnly = {name: self._to_test_statistic(scan_points_StatOnly, NLL_value_StatOnly_raw, ff)
                                         for name, ff in statistics.items()}

            if nullHypothesis is not None:
                idx = int(np.argmin(np.abs(scan_points_StatOnly - nullHypothesis)))
                scan_points_StatOnly_out = scan_points_StatOnly[idx]
                test_statistics_StatOnly_out = {name: arr[idx] for name, arr in test_statistics_StatOnly.items()}
                restricted_mle_StatOnly_out = {name: arr[idx] for name, arr in restricted_mle_StatOnly.items()}
            else:
                scan_points_StatOnly_out, test_statistics_StatOnly_out = scan_points_StatOnly, test_statistics_StatOnly
                restricted_mle_StatOnly_out = restricted_mle_StatOnly

            base = (scan_points_out, test_statistics_out) + ((restricted_mle_out,) if return_rmle else ())
            stat_only = (scan_points_StatOnly_out, test_statistics_StatOnly_out) + \
                        ((restricted_mle_StatOnly_out,) if return_rmle else ())
            return base + stat_only

        else:
            return (scan_points_out, test_statistics_out) + ((restricted_mle_out,) if return_rmle else ())

