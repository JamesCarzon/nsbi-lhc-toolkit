from typing import Union, Any, Dict, Optional, List, Tuple
from joblib import Parallel, delayed
from tqdm import tqdm
import warnings

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar, minimize
from scipy.stats._distn_infrastructure import rv_continuous_frozen

from lf2i.test_statistics._base import TestStatistic
from lf2i.utils.miscellanea import to_np_if_torch, to_torch_if_np
from lf2i.utils.parallel import tqdm_joblib
from lf2i.utils.posterior_ts_inputs import preprocess_estimation_evaluation

_BOUNDS_EPS = 1e-4


class FTS(TestStatistic):

    def __init__(
        self,
        estimator: Union[str, Any],
        poi_dim: int,
        nuisance_dim: int,
        batch_size: int,
        data_dim: int,
        estimator_kwargs: Dict = {},
        verbose: bool = True,
        n_jobs: int = -2,
        param_space_bounds: Optional[List[Tuple[float]]] = None,
        nominal_parameter: Optional[torch.Tensor] = None,
        max_iter: Optional[int] = 1,
        focus_function: Optional[rv_continuous_frozen] = None,
        aux_measurement: Optional[List[rv_continuous_frozen]] = None,
        n_quad: int = 11,
        tail_mass: float = 1e-5,
        poi_only_estimator: bool = False,
        optimizer: str = 'coordinate',
        gpu_eval_chunk_size: int = 2_000,
        gpu_opt_steps: int = 200,
        gpu_opt_lr: float = 0.05,
        gpu_opt_n_starts: int = 1,
        mu_start_bounds: Optional[Tuple[float, float]] = None,
        **posterior_kwargs
    ) -> None:
        super().__init__(acceptance_region='left', estimation_method='posterior')

        if max_iter <= 0:
            raise ValueError("max_iter must be positive")

        if focus_function is not None and not isinstance(focus_function, rv_continuous_frozen):
            raise TypeError(
                f"focus_function must be a frozen scipy distribution (e.g. stats.beta(2, 5)), "
                f"got {type(focus_function)}"
            )
        if focus_function is not None and poi_dim != 1:
            raise NotImplementedError("Quadrature marginalisation is only implemented for poi_dim == 1.")

        if aux_measurement is not None:
            if not isinstance(aux_measurement, list) or not all(
                isinstance(d, rv_continuous_frozen) for d in aux_measurement
            ):
                raise TypeError(
                    "aux_measurement must be a list of frozen scipy distributions "
                    "(e.g. [stats.norm(0.5, 0.25)]), got "
                    f"{type(aux_measurement)}"
                )
            if len(aux_measurement) != nuisance_dim:
                raise ValueError(
                    f"aux_measurement must have one distribution per nuisance dimension "
                    f"(nuisance_dim={nuisance_dim}), got {len(aux_measurement)}"
                )

        self.poi_dim = poi_dim
        self.nuisance_dim = nuisance_dim
        self.param_dim = poi_dim + nuisance_dim
        self.batch_size = batch_size
        self.data_dim = data_dim
        self.estimator = estimator
        try:
            self._input_dtype = next(estimator.parameters()).dtype
        except (StopIteration, AttributeError):
            self._input_dtype = torch.float
        try:
            self._device = next(estimator.parameters()).device
        except (StopIteration, AttributeError):
            self._device = torch.device('cpu')
        self._estimator_trained['posterior'] = True
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.param_space_bounds = param_space_bounds
        if nominal_parameter is not None:
            self.nominal_parameter = nominal_parameter.float().to(self._device)
        elif param_space_bounds is not None:
            self.nominal_parameter = torch.tensor(
                [np.mean(b) for b in param_space_bounds], dtype=torch.float, device=self._device,
            )
        else:
            self.nominal_parameter = torch.zeros(poi_dim + nuisance_dim, dtype=torch.float, device=self._device)
        self.max_iter = max_iter
        if optimizer not in ('coordinate', 'nelder-mead', 'batched-gradient'):
            raise ValueError(
                f"optimizer must be 'coordinate', 'nelder-mead', or 'batched-gradient', got {optimizer!r}"
            )
        self.optimizer = optimizer
        self.focus_function = focus_function
        self.aux_measurement = aux_measurement
        self.n_quad = n_quad
        self.tail_mass = tail_mass
        self.poi_only_estimator = poi_only_estimator
        self.posterior_kwargs = posterior_kwargs

        # GPU usage params
        self.gpu_eval_chunk_size = gpu_eval_chunk_size
        self.gpu_opt_steps = gpu_opt_steps
        self.gpu_opt_lr = gpu_opt_lr
        self.gpu_opt_n_starts = gpu_opt_n_starts
        self.mu_start_bounds = mu_start_bounds

        # Pre-compute GL nodes/weights on [-1, 1] once.
        self._gl_nodes, self._gl_weights = leggauss(self.n_quad)

        # If a focus distribution is provided, pre-compute the quadrature nodes
        # and density-weighted GL weights over the POI support.  This bakes in
        # both the affine remap from [-1,1] -> [a, b] and the focus pdf evaluation,
        # so _marginalize_log_odds only needs to call _maximize_log_odds n_quad times.
        if focus_function is not None:
            self._quad_nodes, self._quad_weights = self._build_quadrature(
                focus_function, param_space_bounds, tail_mass
            )
            # Pre-cache boundary values and first-order slopes of logpdf so that
            # _soft_log_focus() can smoothly extrapolate outside [lo, hi] without
            # calling focus_function.logpdf at runtime (and without producing -inf).
            _eps = 1e-6
            _lo = float(self._quad_nodes[0])
            _hi = float(self._quad_nodes[-1])
            self._log_focus_lo       = float(focus_function.logpdf(_lo))
            self._log_focus_hi       = float(focus_function.logpdf(_hi))
            self._log_focus_slope_lo = (
                float(focus_function.logpdf(_lo + _eps)) - self._log_focus_lo
            ) / _eps
            self._log_focus_slope_hi = (
                self._log_focus_hi - float(focus_function.logpdf(_hi - _eps))
            ) / _eps

    # ------------------------------------------------------------------
    # Quadrature setup (called once at construction)
    # ------------------------------------------------------------------

    def _build_quadrature(self, focus, param_space_bounds, tail_mass):
        lo_dist, hi_dist = tail_mass, 1.0 - tail_mass  # probability space

        if param_space_bounds is not None:
            lo_u = max(float(focus.cdf(param_space_bounds[0][0])), lo_dist)
            hi_u = min(float(focus.cdf(param_space_bounds[0][1])), hi_dist)
        else:
            lo_u, hi_u = lo_dist, hi_dist

        scale = 0.5 * (hi_u - lo_u)
        shift = 0.5 * (hi_u + lo_u)
        u = scale * self._gl_nodes + shift          # GL nodes in probability space

        nodes = focus.ppf(u)                         # mu_i = F^{-1}(u_i)
        weights = self._gl_weights * scale            # pdf cancels via du = f(mu) dmu

        return nodes, weights

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def estimate(self, parameters: torch.Tensor, samples: torch.Tensor) -> None:
        pass

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        parameters: Union[np.ndarray, torch.Tensor],
        samples: Union[np.ndarray, torch.Tensor],
        mode: str,
        param_space_bounds: Optional[List[Tuple[float]]] = None,
        condition_on_poi: bool = False,
    ) -> np.ndarray:
        assert self._check_is_trained(), "Estimator is not trained"

        if param_space_bounds is None:
            param_space_bounds = self.param_space_bounds

        if mode == 'critical_values':
            return -2 * self._compute_for_critical_values(parameters, samples, param_space_bounds, condition_on_poi)
        elif mode == 'confidence_sets':
            return -2 * self._compute_for_confidence_sets(parameters, samples, param_space_bounds, condition_on_poi)
        elif mode == 'diagnostics':
            return -2 * self._compute_for_diagnostics(parameters, samples, param_space_bounds, condition_on_poi)
        else:
            raise ValueError(
                f"Only `critical_values`, `confidence_sets`, and `diagnostics` are supported, got {mode}"
            )

    # ------------------------------------------------------------------
    # Private helpers: compute modes
    # ------------------------------------------------------------------

    def _compute_for_critical_values(self, parameters, samples, param_space_bounds, condition_on_poi=False):
        if parameters.ndim == 1:
            parameters = parameters.unsqueeze(1) if isinstance(parameters, torch.Tensor) else parameters[:, None]

        if not condition_on_poi and self.optimizer == 'batched-gradient':
            parameters_t = to_torch_if_np(parameters).to(self._input_dtype).to(self.nominal_parameter.device)
            samples_t = to_torch_if_np(samples).to(self._input_dtype).to(self.nominal_parameter.device)
            poi_only = self.nuisance_dim == 0 or self.poi_only_estimator

            def chunk_fn(start, end):
                if poi_only:
                    numerator = self._log_lik_batched(parameters_t[start:end], samples_t[start:end])
                else:
                    numerator = self._denominator_method_selector_batched(
                        samples_t[start:end], parameters_t[start:end, :self.poi_dim], param_space_bounds,
                    )
                denominator = self._denominator_method_selector_batched(
                    samples_t[start:end], torch.empty(0), param_space_bounds,
                )
                return numerator - denominator

            result = self._run_batched(
                samples_t.shape[0], chunk_fn, desc=f"Evaluating FTS for {samples_t.shape[0]} points...",
            )
            return result.detach().cpu().numpy().reshape(parameters.shape[0],)

        if not condition_on_poi:
            if self.nuisance_dim == 0 or self.poi_only_estimator:
                def eval_one(idx):
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        numerator = self._log_lik(parameters[idx, :], samples[idx, ...])
                    denominator = self._denominator_method_selector(
                        sample=samples[idx, ...],
                        fixed_poi=torch.empty(0),
                        optimization_bounds=param_space_bounds,
                    )
                    return numerator - denominator

                with tqdm_joblib(tqdm(
                    it := range(samples.shape[0]),
                    desc=f"Evaluating FTS for {len(it)} points...",
                    total=len(it), disable=not self.verbose,
                )) as _:
                    acore = np.array(Parallel(n_jobs=self.n_jobs, prefer='threads' if torch.cuda.is_available() else 'processes')(delayed(eval_one)(i) for i in it))
                return acore.reshape(parameters.shape[0],)
            else:
                def do_one(idx):
                    num = self._denominator_method_selector(
                        sample=samples[idx, ...], fixed_poi=parameters[idx, :self.poi_dim],
                        optimization_bounds=param_space_bounds,
                    )
                    den = self._denominator_method_selector(
                        sample=samples[idx, ...], fixed_poi=torch.empty(0),
                        optimization_bounds=param_space_bounds,
                    )
                    return num - den

                with tqdm_joblib(tqdm(
                    it := range(samples.shape[0]),
                    desc=f"Evaluating FTS for {len(it)} points...",
                    total=len(it), disable=not self.verbose,
                )) as _:
                    acore = np.array(Parallel(n_jobs=self.n_jobs, prefer='threads' if torch.cuda.is_available() else 'processes')(delayed(do_one)(i) for i in it))
                return acore
        else:
            assert self.nuisance_dim > 0 # TODO: If poi_only_estimator, then always returns zero
            def eval_one(idx):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', UserWarning)
                    numerator = self._log_lik(parameters[idx, :], samples[idx, ...])
                denominator = self._denominator_method_selector(
                    sample=samples[idx, ...], fixed_poi=parameters[idx, :self.poi_dim],
                    optimization_bounds=param_space_bounds,
                )
                return numerator - denominator

            with tqdm_joblib(tqdm(
                it := range(samples.shape[0]),
                desc=f"Evaluating FTS for {len(it)} points...",
                total=len(it), disable=not self.verbose,
            )) as _:
                acore = np.array(Parallel(n_jobs=self.n_jobs, prefer='threads' if torch.cuda.is_available() else 'processes')(delayed(eval_one)(i) for i in it))
            return acore.reshape(parameters.shape[0],)

    # TODO: enable batched/GPU eval for this mode too (see _compute_for_critical_values's
    # 'batched-gradient' path) -- not done yet since HybridResampling calls mode='diagnostics'
    # instead of mode='confidence_sets', so this scipy/joblib path is currently unexercised
    # by any GPU-scale script, but a future caller of mode='confidence_sets' would hit it.
    def _compute_for_confidence_sets(self, parameter_grid, samples, param_space_bounds, condition_on_poi=False):
        if parameter_grid.ndim == 1:
            parameter_grid = parameter_grid.unsqueeze(1) if isinstance(parameter_grid, torch.Tensor) else parameter_grid[:, None]
        poi_grid = parameter_grid[:, :self.poi_dim]

        if not condition_on_poi:
            if self.nuisance_dim == 0 or self.poi_only_estimator:
                def eval_one(idx):
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        numerator = np.array([
                            self._log_lik(parameter_grid[j, :], samples[idx, ...])
                            for j in range(parameter_grid.shape[0])
                        ])
                    denominator = self._denominator_method_selector(
                        sample=samples[idx, ...], fixed_poi=torch.empty(0),
                        optimization_bounds=param_space_bounds,
                    )
                    return (numerator - denominator).reshape(1, parameter_grid.shape[0])

                with tqdm_joblib(tqdm(
                    it := range(samples.shape[0]),
                    desc=f"Computing FTS for {len(it)} points...",
                    total=len(it), disable=not self.verbose,
                )) as _:
                    out = np.vstack(Parallel(n_jobs=self.n_jobs, prefer='threads' if torch.cuda.is_available() else 'processes')(delayed(eval_one)(i) for i in it))
                return out
            else:
                def param_grid_loop(sample, denominator):
                    numerator = np.empty(parameter_grid.shape[0])
                    for j in range(parameter_grid.shape[0]):
                        numerator[j] = self._denominator_method_selector(
                            sample=sample, fixed_poi=poi_grid[j, :],
                            optimization_bounds=param_space_bounds,
                        )
                    return numerator - denominator

                with tqdm_joblib(tqdm(
                    it := range(samples.shape[0]),
                    desc=f"Computing FTS for {len(it)}x{parameter_grid.shape[0]} points...",
                    total=len(it), disable=not self.verbose,
                )) as _:
                    out = np.vstack(Parallel(n_jobs=self.n_jobs, prefer='threads' if torch.cuda.is_available() else 'processes')(delayed(
                        lambda idx: param_grid_loop(
                            sample=samples[idx, ...],
                            denominator=self._denominator_method_selector(
                                sample=samples[idx, ...], fixed_poi=torch.empty(0),
                                optimization_bounds=param_space_bounds,
                            ),
                        ).reshape(1, -1)
                    )(i) for i in it))
                return out
        else:
            assert self.nuisance_dim > 0
            def param_grid_loop(sample):
                numerator = np.empty(parameter_grid.shape[0])
                denominator = np.empty(parameter_grid.shape[0])
                for j in range(parameter_grid.shape[0]):
                    # numerator should just be log likelihood at parameter_grid[j, :]
                    # denominator should be sup_nu log likelihood at fixed POI = parameter_grid[j, :self.poi_dim]
                    numerator[j] = self._log_lik(parameter_grid[j, :], sample)
                    denominator[j] = self._denominator_method_selector(
                        sample=sample, fixed_poi=parameter_grid[j, :self.poi_dim],
                        optimization_bounds=param_space_bounds,
                    )
                return numerator - denominator

            with tqdm_joblib(tqdm(
                it := range(samples.shape[0]),
                desc=f"Computing FTS for {len(it)}x{parameter_grid.shape[0]} points...",
                total=len(it), disable=not self.verbose,
            )) as _:
                out = np.vstack(Parallel(n_jobs=self.n_jobs, prefer='threads' if torch.cuda.is_available() else 'processes')(delayed(
                    lambda idx: param_grid_loop(
                        sample=samples[idx, ...],
                    ).reshape(1, -1)
                )(i) for i in it))
            return out

    def _compute_for_diagnostics(self, parameters, samples, param_space_bounds, condition_on_poi=False):
        return self._compute_for_critical_values(parameters, samples, param_space_bounds, condition_on_poi)

    # ------------------------------------------------------------------
    # Private helpers: log-probability
    # ------------------------------------------------------------------

    def _log_lik(self, parameter, sample):
        parameter = to_torch_if_np(parameter).to(self._input_dtype)
        sample = to_torch_if_np(sample).to(self._input_dtype)
        if parameter.dim() == 1:
            parameter = parameter.unsqueeze(0)
        if sample.dim() == 2:
            sample = sample.unsqueeze(0)
        theta = parameter[:, :self.poi_dim] if self.poi_only_estimator else parameter
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter('ignore', UserWarning)
            log_prob = self.estimator.log_prob(
                theta=theta, x=sample, **self.posterior_kwargs,
            ).double()

        if self.aux_measurement is not None:
            for i, aux_dist in enumerate(self.aux_measurement):
                nu_i = float(parameter[0, self.poi_dim + i])
                log_prob = log_prob + aux_dist.logpdf(nu_i)

        val = log_prob.item()
        return val if np.isfinite(val) else -1e10

    def _marg_log_lik(self, parameter, sample, epsilon=1e-4):
        raise NotImplementedError("Marginal log-likelihood is approximated via quadrature, so this method is not implemented.")

    # ------------------------------------------------------------------
    # Private helpers: smooth log-focus extrapolation
    # ------------------------------------------------------------------

    def _soft_log_focus(self, poi_val: float) -> float:
        """Return log focus_function.pdf(poi_val), extrapolating smoothly outside
        the quadrature boundary [lo, hi] via a first-order Taylor expansion.

        Inside [lo, hi] this is identical to focus_function.logpdf(poi_val).
        Outside, instead of returning -inf (which collapses the numerator of the
        test statistic to -1e10 and causes a spike to +2e10 after the -2x
        scaling), we continue along the tangent line of logpdf at the boundary.
        For unimodal focus distributions the slope at hi is negative, so the
        extrapolated value still decreases as the POI moves further from the
        high-mass region — the statistic just rises smoothly rather than jumping.

        The boundary values and slopes are pre-computed once in __init__ so this
        method is pure arithmetic at evaluation time.
        """
        lo = float(self._quad_nodes[0])
        hi = float(self._quad_nodes[-1])

        if poi_val < lo:
            return self._log_focus_lo + self._log_focus_slope_lo * (poi_val - lo)
        elif poi_val > hi:
            return self._log_focus_hi + self._log_focus_slope_hi * (poi_val - hi)
        else:
            return float(self.focus_function.logpdf(poi_val))

    # ------------------------------------------------------------------
    # Private helpers: maximization / marginalization
    # ------------------------------------------------------------------

    def _denominator_method_selector(self, sample, fixed_poi, optimization_bounds, condition_on_poi=False):
        if self.focus_function is not None:
            return self._marginalize_log_odds(sample, fixed_poi, optimization_bounds, condition_on_poi=condition_on_poi)
        else:
            return self._maximize_log_odds(sample, fixed_poi, optimization_bounds, condition_on_poi=condition_on_poi)

    def _maximize_log_odds(self, sample, fixed_poi, optimization_bounds, argmax=False, condition_on_poi=False):
        assert fixed_poi.shape[0] in [0, self.poi_dim]

        if isinstance(sample,    np.ndarray): sample    = torch.from_numpy(sample)
        if isinstance(fixed_poi, np.ndarray): fixed_poi = torch.from_numpy(fixed_poi)
        sample = sample.to(self.nominal_parameter.device)
        fixed_poi = fixed_poi.to(self.nominal_parameter.device)

        if fixed_poi.shape[0] > 0:
            opt_dims = range(0) if self.poi_only_estimator else range(self.poi_dim, self.param_dim)
            nominal_parameter = torch.cat((
                fixed_poi.float(),
                self.nominal_parameter[self.poi_dim:],
            ))
        else:
            opt_dims = range(self.poi_dim) if self.poi_only_estimator else range(self.param_dim)
            nominal_parameter = self.nominal_parameter.clone()

        opt_dims_list = list(opt_dims)
        if self.optimizer == 'nelder-mead' and len(opt_dims_list) > 0:
            x0 = nominal_parameter[opt_dims_list].detach().cpu().numpy().astype(float)

            def objective_nm(x):
                param = nominal_parameter.clone()
                for i, pdx in enumerate(opt_dims_list):
                    param[pdx] = x[i]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', UserWarning)
                    val = float(-self._log_lik(param, sample))
                return val if np.isfinite(val) else 1e10

            bounds_for_nm = (
                [(lo, hi - _BOUNDS_EPS) for lo, hi in (optimization_bounds[pdx] for pdx in opt_dims_list)]
                if optimization_bounds is not None else None
            )
            result = minimize( # TODO: Gradient based optimization if estimator is torch module?
                objective_nm,
                x0,
                method='Nelder-Mead',
                bounds=bounds_for_nm,
                options={'maxiter': self.max_iter * 1000, 'xatol': 1e-6, 'fatol': 1e-6},
            )
            for i, pdx in enumerate(opt_dims_list):
                nominal_parameter[pdx] = result.x[i]
        else:
            for _ in range(self.max_iter):
                current = nominal_parameter.clone()
                for pdx in opt_dims_list:
                    def objective(theta_j, _pdx=pdx):
                        param = current.clone(); param[_pdx] = theta_j
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', UserWarning)
                            return -self._log_lik(param, sample)
                    if optimization_bounds is not None: # TODO: Gradient based optimization if estimator is torch module?
                        lo, hi = optimization_bounds[pdx]
                        result = minimize_scalar(objective, bounds=(lo, hi - _BOUNDS_EPS), method='bounded')
                    else:
                        result = minimize_scalar(objective, method='brent')
                    current[pdx] = result.x
                nominal_parameter = current.clone()

        return nominal_parameter if argmax else self._log_lik(nominal_parameter, sample)

    def _marginalize_log_odds(self, sample, fixed_poi, optimization_bounds, argmax=False, condition_on_poi=False):
        """Focus-weighted marginal log-likelihood via pre-computed GL quadrature.

        Numerator (fixed_poi provided):
            profile log-lik over nuisance + log focus pdf at fixed POI.
            Outside the quadrature boundary [lo, hi], log focus pdf is
            extrapolated linearly via _soft_log_focus() rather than collapsing
            to -inf, preventing the test statistic from spiking to +2e10.

        Denominator (fixed_poi empty):
            log integral of [max_nu p(x; mu, nu)] * focus.pdf(mu) dmu,
            approximated with the n_quad nodes pre-computed in __init__.
            Nodes and density-weighted GL weights are fixed at construction;
            this call only evaluates _maximize_log_odds at those n_quad points.
        """
        assert fixed_poi.shape[0] in [0, self.poi_dim]

        if isinstance(sample,    np.ndarray): sample    = torch.from_numpy(sample)
        if isinstance(fixed_poi, np.ndarray): fixed_poi = torch.from_numpy(fixed_poi)

        # --- Numerator ---
        if fixed_poi.shape[0] > 0:
            profile_ll = self._maximize_log_odds(
                sample=sample, fixed_poi=fixed_poi,
                optimization_bounds=optimization_bounds, argmax=False,
            )
            # Use smooth extrapolation instead of raw logpdf so that POI values
            # just outside the high-tail-mass boundary don't produce -inf and
            # cause a discontinuous spike in the test statistic.
            log_focus = self._soft_log_focus(float(fixed_poi[0]))
            val = profile_ll + log_focus
            return val if np.isfinite(val) else -1e10

        # --- Denominator: evaluate profile log-lik at pre-computed GL nodes ---
        log_vals = np.empty(self.n_quad)
        for k, mu_val in enumerate(self._quad_nodes):
            mu = torch.tensor([mu_val], dtype=torch.float, device=self.nominal_parameter.device)
            profile_ll = self._maximize_log_odds(
                sample=sample, fixed_poi=mu,
                optimization_bounds=optimization_bounds, argmax=False,
            )
            log_vals[k] = profile_ll if np.isfinite(profile_ll) else -np.inf

        finite = np.isfinite(log_vals)
        if not finite.any():
            return -1e10

        # Numerically stable logsumexp: weights already absorb focus.pdf and Jacobian
        log_shift = log_vals[finite].max()
        integral  = np.sum(self._quad_weights[finite] * np.exp(log_vals[finite] - log_shift))

        return -1e10 if integral <= 0.0 else np.log(integral) + log_shift

    # ------------------------------------------------------------------
    # Private helpers: restricted MLEs for confidence sets
    # ------------------------------------------------------------------

    def _compute_restricted_mle_for_confidence_sets(
        self,
        parameter_grid: Union[np.ndarray, torch.Tensor],
        samples: Union[np.ndarray, torch.Tensor],
        param_space_bounds: List[List[float]],
    ) -> np.ndarray:
        """Compute the restricted MLE of all parameters for each (grid point, sample) pair.
 
        For each point in `parameter_grid` and each observed sample, the POI is held fixed
        at the grid value and the nuisance parameters are profiled out via
        `_maximize_log_odds(..., argmax=True)`.  When `nuisance_dim == 0` there is nothing
        to profile, so the grid point itself is returned (broadcast across samples).
 
        Used by the hybrid-resampling branch of NACS to supply parameter-specific critical
        values: `restricted_mles[i]` (shape `(n_grid, param_dim)`) is fed into the
        calibration model for the i-th observed sample.
 
        Parameters
        ----------
        parameter_grid : Union[np.ndarray, torch.Tensor]
            Grid of parameter values, shape `(n_grid, param_dim)`.
        samples : Union[np.ndarray, torch.Tensor]
            Observed samples, shape `(n_samples, batch_size, data_dim)`.
        param_space_bounds : List[List[float]]
            Bounds for every parameter dimension (POIs first, then nuisances).
            Passed directly to `_maximize_log_odds`.
 
        Returns
        -------
        np.ndarray
            Shape `(n_samples, n_grid, param_dim)`.
            `out[i, j, :]` is the restricted MLE at grid point `j` for sample `i`.
        """
        if isinstance(parameter_grid, np.ndarray):
            parameter_grid = torch.from_numpy(parameter_grid).float()
        if isinstance(samples, np.ndarray):
            samples = torch.from_numpy(samples).float()
 
        poi_grid = parameter_grid[:, :self.poi_dim]
 
        if self.nuisance_dim == 0:
            # Nothing to profile: the restricted MLE is the grid point itself.
            # Broadcast to (n_samples, n_grid, param_dim) without copying data.
            return (
                parameter_grid
                .unsqueeze(0)
                .expand(samples.shape[0], -1, -1)
                .numpy()
            )
        elif self.optimizer == 'batched-gradient':
            device = self.nominal_parameter.device
            n_samples, n_grid = samples.shape[0], parameter_grid.shape[0]
            expanded_samples = samples.to(self._input_dtype).to(device).repeat_interleave(n_grid, dim=0)
            expanded_poi = poi_grid.to(self._input_dtype).to(device).repeat(n_samples, 1)

            def chunk_fn(start, end):
                return self._maximize_log_odds_batched(
                    expanded_samples[start:end], expanded_poi[start:end],
                    optimization_bounds=param_space_bounds, argmax=True,
                )

            out = self._run_batched(
                expanded_samples.shape[0], chunk_fn,
                desc=f"Computing FTS restricted MLE for {n_samples}x{n_grid} points...",
            )
            return out.detach().cpu().numpy().reshape(n_samples, n_grid, self.param_dim)
        else:
            def param_grid_loop(sample: torch.Tensor) -> np.ndarray:
                mle = np.empty(shape=(parameter_grid.shape[0], self.param_dim))
                for j in range(parameter_grid.shape[0]):
                    mle[j, :] = to_np_if_torch(
                        self._maximize_log_odds(
                            sample=sample,
                            fixed_poi=poi_grid[j, :],
                            optimization_bounds=param_space_bounds,
                            argmax=True,
                        )
                    )
                return mle
 
            with tqdm_joblib(tqdm(
                it := range(samples.shape[0]),
                desc=f"Computing FTS restricted MLE for {len(it)}x{parameter_grid.shape[0]} points...",
                total=len(it),
                disable=not self.verbose,
            )) as _:
                out = np.vstack(Parallel(n_jobs=self.n_jobs, prefer='threads' if torch.cuda.is_available() else 'processes')(delayed(
                    lambda idx: param_grid_loop(samples[idx, ...]).reshape(
                        1, parameter_grid.shape[0], self.param_dim
                    )
                )(i) for i in it))
            return out

    # ------------------------------------------------------------------
    # Private helpers: batched GPU optimizer (optimizer == 'batched-gradient')
    # ------------------------------------------------------------------

    def _log_lik_batched(self, parameters: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        """Vectorized `_log_lik`: one forward pass for a whole chunk, no optimization."""
        parameters = to_torch_if_np(parameters).to(self._input_dtype).to(self.nominal_parameter.device)
        samples = to_torch_if_np(samples).to(self._input_dtype).to(self.nominal_parameter.device)
        theta = parameters[:, :self.poi_dim] if self.poi_only_estimator else parameters
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter('ignore', UserWarning)
            log_prob = self.estimator.log_prob(theta=theta, x=samples).double()
        return torch.nan_to_num(log_prob, nan=-1e10, posinf=1e10, neginf=-1e10)

    def _maximize_log_odds_batched(
        self, samples: torch.Tensor, fixed_poi: torch.Tensor, optimization_bounds=None, argmax: bool = False,
    ):
        """Batched replacement for `_maximize_log_odds`: optimizes an entire chunk of
        points at once via Adam instead of one scipy optimization per point.

        `samples`: (N, batch_size, data_dim). `fixed_poi`: either shape (0,) (optimize
        the full `param_dim` -- joint MLE) or (N, poi_dim) (optimize only the nuisance
        dims at a per-row fixed POI).
        """
        device = self.nominal_parameter.device
        samples = to_torch_if_np(samples).to(self._input_dtype).to(device)
        fixed_poi = to_torch_if_np(fixed_poi).to(self._input_dtype).to(device)
        n = samples.shape[0]

        theta = self.nominal_parameter.unsqueeze(0).expand(n, -1).clone().to(device)
        if fixed_poi.shape[-1] > 0:
            opt_dims = list(range(0)) if self.poi_only_estimator else list(range(self.poi_dim, self.param_dim))
            theta[:, :self.poi_dim] = fixed_poi
        else:
            opt_dims = list(range(self.poi_dim)) if self.poi_only_estimator else list(range(self.param_dim))

        if len(opt_dims) == 0:
            log_prob = self._log_lik_batched(theta, samples)
            return theta if argmax else log_prob

        fixed_dims = [d for d in range(self.param_dim) if d not in opt_dims]
        fixed_vals = theta[:, fixed_dims].detach() if fixed_dims else None

        # Multi-start: only for optimizations over more than one dimension (the joint-MLE search),
        # and only when the caller opted in via gpu_opt_n_starts/mu_start_bounds. Deterministic grid,
        # spread across the physical mu_start_bounds for the POI dim(s), every other optimized dim
        # (nu, ...) held at its nominal value for every start -- targets the boundary-pinning failure
        # mode where a single start at nominal_parameter never escapes toward the true (small) mu.
        n_starts = (
            self.gpu_opt_n_starts
            if (self.gpu_opt_n_starts > 1 and self.mu_start_bounds is not None and len(opt_dims) > 1)
            else 1
        )
        if n_starts > 1:
            mu_starts = torch.linspace(
                self.mu_start_bounds[0], self.mu_start_bounds[1], n_starts, device=device, dtype=theta.dtype,
            )
            start_theta = self.nominal_parameter.unsqueeze(0).expand(n_starts, -1).clone().to(device)
            start_theta[:, :self.poi_dim] = mu_starts.unsqueeze(1).expand(-1, self.poi_dim)
            free_init = start_theta[:, opt_dims].unsqueeze(0).expand(n, -1, -1).reshape(n * n_starts, -1).clone()
            samples = samples.repeat_interleave(n_starts, dim=0)
            if fixed_vals is not None:
                fixed_vals = fixed_vals.repeat_interleave(n_starts, dim=0)
        else:
            free_init = theta[:, opt_dims].clone()

        free = free_init.detach().requires_grad_(True)
        n_eff = free.shape[0]

        optimizer = torch.optim.Adam([free], lr=self.gpu_opt_lr)
        for _ in range(self.gpu_opt_steps):
            optimizer.zero_grad()
            full = torch.empty(n_eff, self.param_dim, dtype=free.dtype, device=device)
            full[:, opt_dims] = free
            if fixed_dims:
                full[:, fixed_dims] = fixed_vals
            theta_batch = full[:, :self.poi_dim] if self.poi_only_estimator else full
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                log_prob = self.estimator.log_prob(theta=theta_batch, x=samples)
            loss = -log_prob.sum()
            loss.backward()
            optimizer.step()
            if optimization_bounds is not None:
                with torch.no_grad():
                    for i, pdx in enumerate(opt_dims):
                        lo, hi = optimization_bounds[pdx]
                        free[:, i].clamp_(lo, hi - _BOUNDS_EPS) # TOTRY: Only set \hat{\mu} to |\hat{\mu}| to smooth out boundary behavior?

        with torch.no_grad():
            full = torch.empty(n_eff, self.param_dim, dtype=free.dtype, device=device)
            full[:, opt_dims] = free
            if fixed_dims:
                full[:, fixed_dims] = fixed_vals
            final_log_prob = self._log_lik_batched(full, samples)

        if n_starts > 1:
            full = full.reshape(n, n_starts, self.param_dim)
            final_log_prob = final_log_prob.reshape(n, n_starts)
            best = final_log_prob.argmax(dim=1)
            row_idx = torch.arange(n, device=device)
            full = full[row_idx, best]
            final_log_prob = final_log_prob[row_idx, best]

        return full.detach() if argmax else final_log_prob

    def _run_batched(self, n_rows: int, chunk_fn, desc: str):
        """Chunk-and-concatenate driver replacing the joblib.Parallel/tqdm_joblib loop
        used by the scipy path -- caps GPU memory for the `_marginalize_log_odds_batched`
        denominator path, which expands each row by `n_quad`.
        """
        chunk_size = max(1, self.gpu_eval_chunk_size)
        outputs = []
        with tqdm(
            range(0, n_rows, chunk_size), desc=desc, disable=not self.verbose,
        ) as pbar:
            for start in pbar:
                end = min(start + chunk_size, n_rows)
                outputs.append(chunk_fn(start, end))
        return torch.cat(outputs, dim=0)

    def _marginalize_log_odds_batched(self, samples, fixed_poi, optimization_bounds=None, argmax=False):
        """Batched replacement for `_marginalize_log_odds`, algebraically identical to it
        (same `_soft_log_focus` extrapolation / logsumexp formula) but vectorized across
        the whole chunk of `samples` instead of looping per-row.

        Denominator branch expands each row into `n_quad` rows (one per pre-computed GL
        node) via `repeat_interleave`/`repeat`, evaluates all of them with a single
        `_maximize_log_odds_batched` call, then reshapes back to (N, n_quad) for the
        combine -- no further internal chunking, since the caller (`_run_batched` in
        `_compute_for_critical_values`/`_compute_restricted_mle_for_confidence_sets`)
        already bounds N via `self.gpu_eval_chunk_size`.
        """
        device = self.nominal_parameter.device
        samples = to_torch_if_np(samples).to(self._input_dtype).to(device)
        fixed_poi = to_torch_if_np(fixed_poi).to(self._input_dtype).to(device)
        n = samples.shape[0]

        # --- Numerator: fixed_poi given per row ---
        if fixed_poi.shape[-1] > 0:
            profile_ll = self._maximize_log_odds_batched(
                samples, fixed_poi, optimization_bounds=optimization_bounds, argmax=False,
            )
            lo, hi = float(self._quad_nodes[0]), float(self._quad_nodes[-1])
            poi_np = fixed_poi[:, 0].detach().cpu().numpy()
            log_focus_np = np.where(
                poi_np < lo, self._log_focus_lo + self._log_focus_slope_lo * (poi_np - lo),
                np.where(
                    poi_np > hi, self._log_focus_hi + self._log_focus_slope_hi * (poi_np - hi),
                    self.focus_function.logpdf(poi_np),
                ),
            )
            log_focus = torch.as_tensor(log_focus_np, dtype=profile_ll.dtype, device=profile_ll.device)
            val = profile_ll + log_focus
            return torch.where(torch.isfinite(val), val, torch.full_like(val, -1e10))

        # --- Denominator: profile log-lik at pre-computed GL nodes, batched over samples x quad nodes ---
        n_quad = self.n_quad
        expanded_samples = samples.repeat_interleave(n_quad, dim=0)
        mu_tile = torch.as_tensor(self._quad_nodes, dtype=self._input_dtype, device=device).unsqueeze(1)
        expanded_fixed_poi = mu_tile.repeat(n, 1)

        profile_ll_flat = self._maximize_log_odds_batched(
            expanded_samples, expanded_fixed_poi, optimization_bounds=optimization_bounds, argmax=False,
        )
        log_vals = profile_ll_flat.reshape(n, n_quad)

        weights = torch.as_tensor(self._quad_weights, dtype=log_vals.dtype, device=device).unsqueeze(0).expand(n, -1)
        finite = torch.isfinite(log_vals)
        neg_inf = torch.full_like(log_vals, float('-inf'))
        log_vals_masked = torch.where(finite, log_vals, neg_inf)

        # Numerically stable logsumexp: weights already absorb focus.pdf and Jacobian
        log_shift = log_vals_masked.amax(dim=1)
        has_finite = torch.isfinite(log_shift)
        log_shift_safe = torch.where(has_finite, log_shift, torch.zeros_like(log_shift))
        exp_term = torch.where(
            finite, weights * torch.exp(log_vals - log_shift_safe.unsqueeze(1)), torch.zeros_like(log_vals),
        )
        integral = exp_term.sum(dim=1)

        return torch.where(
            has_finite & (integral > 0),
            torch.log(integral.clamp_min(1e-300)) + log_shift_safe,
            torch.full_like(integral, -1e10),
        )

    def _denominator_method_selector_batched(self, samples, fixed_poi, optimization_bounds):
        """Batched sibling of `_denominator_method_selector` (no `condition_on_poi` support,
        unused by `optimizer='batched-gradient'` callers -- see `_compute_for_critical_values`).
        """
        if self.focus_function is not None:
            return self._marginalize_log_odds_batched(samples, fixed_poi, optimization_bounds)
        else:
            return self._maximize_log_odds_batched(samples, fixed_poi, optimization_bounds)