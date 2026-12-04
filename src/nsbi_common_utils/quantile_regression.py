from typing import Union, Dict, Any, Sequence
import os
import warnings

import numpy as np
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import make_scorer, mean_pinball_loss
from catboost import CatBoostRegressor


def _preprocess_train_quantile_regression(test_statistics, parameters, param_dim):
    """
    Validate and reshape training data for a quantile regressor.

    Numpy-only reimplementation of lf2i's
    ``utils.calibration_diagnostics_inputs.preprocess_train_quantile_regression``
    (dropped the torch branch since ``train_qr_algorithm`` here only
    supports numpy-based algorithms, e.g. CatBoost).
    """
    test_statistics = np.asarray(test_statistics).reshape(-1)
    parameters = np.asarray(parameters).reshape(-1, param_dim)
    finite = np.isfinite(test_statistics) & np.isfinite(parameters).all(axis=1)
    if not finite.all():
        warnings.warn(f"Dropping {(~finite).sum()} non-finite row(s) before training.")
        test_statistics, parameters = test_statistics[finite], parameters[finite]
    return test_statistics, parameters


def _select_n_jobs(n_jobs: int) -> int:
    """Resolve a joblib-style n_jobs value (negative = "all but |n_jobs|-1 cores").
    Reimplementation of lf2i's ``utils.miscellanea.select_n_jobs``."""
    if n_jobs < -1:
        return max(1, os.cpu_count() + 1 + n_jobs)
    elif n_jobs == -1:
        return os.cpu_count()
    elif n_jobs == 0:
        raise ValueError('n_jobs must be greater than 0')
    return n_jobs


def multi_quantile_mean_pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: Union[float, Sequence[float]]
) -> float:
    if isinstance(alpha, float):
        return mean_pinball_loss(y_true=y_true, y_pred=y_pred, alpha=alpha)
    else:
        return np.mean([mean_pinball_loss(y_true=y_true, y_pred=y_pred[:, i], alpha=a) for i, a in enumerate(alpha)])


def train_qr_algorithm(
    test_statistics: np.ndarray,
    parameters: np.ndarray,
    algorithm: Union[str, Any],
    alpha: Union[float, Sequence[float]],
    param_dim: int,
    algorithm_kwargs: Union[Dict[str, Any], Dict[str, Dict[str, Any]]] = {},
    verbose: bool = True,
    n_jobs: int = -2
) -> Any:
    """Dispatcher to train different quantile regressors and estimate critical values.

    Parameters
    ----------
    test_statistics : np.ndarray
        The i-th element is the test statistics evaluated on the i-th element of `poi` (i.e., :math:`\theta_i`) and on :math:`x \sim F_{\theta_i}`.
    parameters : np.ndarray
        Parameters of interest in the calibration set.
    algorithm : Union[str, Any]
        Either 'cat-gb' for gradient boosted trees, 'iqn' for an implicit quantile network
        (nsbi_common_utils.iqn.IQNRegressor; algorithm_kwargs are its arguments), or a custom algorithm (Any).
        The latter must implement the `fit(X=..., y=...)` method.
        ('nn' is not supported by this lf2i-free adaptation -- see Raises below.)
    alpha : Union[float, Sequence[float]]
        The alpha quantile of the test statistic to be estimated. 
        E.g., for 90% confidence intervals, it should be 0.9 if the acceptance region of the test statistic is on the left of the critical value. 
        Similarly, it should be 0.1 if the acceptance region of the test statistic is on the right of the critical value. 
        Must be in the range `(0, 1)`. NOTE: There is currently no explicit way of avoiding quantile crossings when estimating multiple quantiles simultaneously.
    param_dim: int
        Dimensionality of the parameter.
    algorithm_kwargs : Union[Dict[str, Any], Dict[str, Dict[str, Any]]], optional
        Keyword arguments for the desired algorithm, by default {}.
        If algorithm == 'nn', then 'hidden_layer_shapes', 'epochs' and 'batch_size' must be present.
        If algorithm == 'cat-gb', pass {'cv': hp_dist} to do a randomized search over the hyperparameters in hp_dist (a `Dict`) via 5-fold cross validation. 
        Include 'n_iter' as a key to decide how many hyperparameter setting to sample for randomized search. Defaults to 10.
    verbose: bool, optional
        Whether to print information on the hyper-parameter search for quantile regression, by default True.
    n_jobs : int, optional
        Number of workers to use when doing random search with 5-fold CV. By default -2, which uses all cores minus one. If -1, use all cores.
        `n_jobs == -1` uses all cores. If `n_jobs < -1`, then `n_jobs = os.cpu_count()+1+n_jobs`.

    Returns
    -------
    Any
        Fitted quantile regressor.

    Raises
    ------
    ValueError
        Only 'cat-gb' or an instantiated custom quantile regressor (Any) is
        currently accepted as algorithm.
    NotImplementedError
        algorithm == 'nn' is not currently supported by this (lf2i-free)
        adaptation -- the torch FeedForwardNN/QuantileLoss/LearnerRegression
        machinery it depended on isn't available here. Use 'cat-gb' or pass
        a pre-instantiated custom estimator instead.
    """
    if isinstance(alpha, Sequence):
        warnings.warn('You passed a sequence of levels alpha. Note that the current implementation cannot ensure quantile crossings will not happen.')
    n_jobs = _select_n_jobs(n_jobs)

    if isinstance(algorithm, str):
        if algorithm == "cat-gb":
            if isinstance(alpha, Sequence):
                alpha_string = str(alpha).replace('[', '').replace(']', '').replace(' ', '')
            if 'cv' in algorithm_kwargs:
                algorithm = RandomizedSearchCV(
                    estimator=CatBoostRegressor(
                        loss_function=f'Quantile:alpha={alpha}' if isinstance(alpha, float) else f'MultiQuantile:alpha={alpha_string}',
                        silent=True,
                        allow_writing_files=True if verbose else False
                    ),
                    param_distributions=algorithm_kwargs['cv'],
                    n_iter=10 if 'n_iter' not in algorithm_kwargs else algorithm_kwargs['n_iter'],
                    scoring=make_scorer(multi_quantile_mean_pinball_loss, alpha=alpha, greater_is_better=False),
                    n_jobs=n_jobs,
                    refit=True,
                    cv=5,
                    verbose=1 if verbose else 0
                )
            else:
                algorithm = CatBoostRegressor(
                    loss_function=f'Quantile:alpha={alpha}' if isinstance(alpha, float) else f'MultiQuantile:alpha={alpha_string}',
                    **algorithm_kwargs
                )
            test_statistics, parameters = _preprocess_train_quantile_regression(test_statistics, parameters, param_dim)
            algorithm.fit(X=parameters, y=test_statistics)
        elif algorithm == "iqn":
            # Implicit quantile network (nsbi_common_utils.iqn); algorithm_kwargs go to IQNRegressor.
            from nsbi_common_utils.iqn import IQNFixedLevels
            test_statistics, parameters = _preprocess_train_quantile_regression(test_statistics, parameters, param_dim)
            algorithm = IQNFixedLevels(alpha=alpha if isinstance(alpha, float) else list(alpha), **algorithm_kwargs)
            algorithm.fit(X=parameters, y=test_statistics)
        elif algorithm == 'nn':
            raise NotImplementedError(
                "algorithm='nn' relied on lf2i.calibration.torch_utils (FeedForwardNN/"
                "QuantileLoss/LearnerRegression), which this adaptation does not port "
                "(source unavailable locally, and not needed for 'cat-gb' use cases). "
                "Use algorithm='cat-gb' or pass a pre-instantiated custom estimator."
            )
        else:
            raise ValueError(f"Only 'cat-gb', 'iqn' or a custom algorithm (Any) are currently supported, got {algorithm}")
    else:
        test_statistics, parameters = _preprocess_train_quantile_regression(test_statistics, parameters, param_dim)
        algorithm.fit(X=parameters, y=test_statistics)

    return algorithm