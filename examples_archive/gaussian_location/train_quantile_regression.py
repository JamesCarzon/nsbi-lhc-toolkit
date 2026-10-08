"""Quantile-regression calibration for the Gaussian-location-scale example:
draws (mu, sigma) from a uniform prior, throws one toy per draw, evaluates
LRS/FTS at the toy's own true mu (null-hypothesis convention, matching
examples/FAIR_universe_Higgs_tautau/scripts/train_quantile_regression.py),
and trains one CatBoost quantile-regression model per statistic predicting
its (1sigma, 2sigma) critical value as a function of
(mu, sigma_hat(mu)) -- sigma_hat(mu) being the OBSERVABLE restricted MLE of
sigma at that mu, not the (unknown, in a real experiment) true sigma.

Fully closed-form (see gaussian_location_model.py) -- no Minuit/JAX, no
per-worker model-build caching needed, so calibration is a vectorized numpy
pass over chunks of draws (rather than a per-toy loop) -- chunked, not one
single (n_samples, n, scan_size) array, since that blows up memory fast
(e.g. 100k samples x 100 obs/toy x 251 scan points x 8 bytes ~= 19GB if done
in one shot).
"""
import argparse
import logging
import os

import numpy as np

from nsbi_common_utils.trunct import trunct
from nsbi_common_utils.quantile_regression import train_qr_algorithm

import gaussian_location_model as glm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train QR critical-value models for the Gaussian-location example."
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--n_samples", type=int, default=None, help="Override config's n_samples.")
    parser.add_argument("--seed", type=int, default=None, help="Override config's seed.")
    parser.add_argument("--chunk", type=int, default=5000, help="Calibration draws processed per chunk.")
    return parser.parse_args()


def _build_statistics(statistics_cfg):
    return {name: (trunct(**cfg) if cfg is not None else None) for name, cfg in statistics_cfg.items()}


def main():
    args = parse_args()
    cfg = glm.load_config(args.config)
    qr_cfg = cfg["train_quantile_regression"]

    seed = args.seed if args.seed is not None else qr_cfg["seed"]
    n_samples = args.n_samples if args.n_samples is not None else qr_cfg["n_samples"]
    n = cfg["model"]["n"]
    mu_prior = tuple(qr_cfg["priors"]["mu"])
    sigma_prior = tuple(qr_cfg["priors"]["sigma"])

    ts_cfg = cfg["test_statistics"]
    scan_range = tuple(ts_cfg["scan_range"])
    scan_size = ts_cfg["scan_size"]
    mu_grid = np.linspace(scan_range[0], scan_range[1], scan_size)
    statistics_cfg = glm.load_statistics_config(ts_cfg)
    statistics = _build_statistics(statistics_cfg)
    statistic_names = list(statistics_cfg)

    alpha_levels = qr_cfg["quantile_regression"]["alpha_levels"]
    alphas = [lvl["alpha"] for lvl in alpha_levels]
    algorithm = qr_cfg["quantile_regression"]["algorithm"]
    algorithm_kwargs = qr_cfg["quantile_regression"].get("algorithm_kwargs", {})

    models_dir = qr_cfg["output"]["models_dir"]
    os.makedirs(models_dir, exist_ok=True)

    logger.info(f"Drawing {n_samples} (mu, sigma) samples from uniform priors "
                f"mu~{mu_prior}, sigma~{sigma_prior} (seed={seed}), n={n} obs/toy, "
                f"chunk={args.chunk}")
    rng = np.random.default_rng(seed)
    mu_true = rng.uniform(mu_prior[0], mu_prior[1], size=n_samples)
    sigma_true = rng.uniform(sigma_prior[0], sigma_prior[1], size=n_samples)

    logger.info(f"{len(statistic_names)} named statistics configured: {statistic_names}")

    # Chunked over calibration draws -- a single (n_samples, n, scan_size)
    # array would blow up memory at large n_samples/n (see module docstring).
    # Each chunk only needs to keep the toy's-own-true-mu value per
    # statistic (1D, cheap) plus the (mu, sigma_hat(mu)) feature pair.
    y_by_name = {name: [] for name in statistic_names}
    parameters_chunks = []
    for start in range(0, n_samples, args.chunk):
        end = min(start + args.chunk, n_samples)
        mu_chunk, sigma_chunk = mu_true[start:end], sigma_true[start:end]

        x = rng.normal(mu_chunk[:, None], sigma_chunk[:, None], size=(end - start, n))
        sigma_hat_grid = glm.restricted_sigma_mle(x, mu_grid)  # (chunk, M)
        nll_raw_grid = glm.profile_nll(x, mu_grid, sigma_hat=sigma_hat_grid)

        idx_null = np.argmin(np.abs(mu_grid[None, :] - mu_chunk[:, None]), axis=1)
        rows = np.arange(end - start)
        sigma_hat_at_null = sigma_hat_grid[rows, idx_null]
        parameters_chunks.append(np.column_stack([mu_chunk, sigma_hat_at_null]))

        for name in statistic_names:
            stat_grid = glm.to_test_statistic(mu_grid, nll_raw_grid, statistics[name])  # (chunk, M)
            y_by_name[name].append(stat_grid[rows, idx_null])

        logger.info(f"Processed {end}/{n_samples} calibration draws")

    parameters = np.concatenate(parameters_chunks, axis=0)
    for name in statistic_names:
        y = np.concatenate(y_by_name[name])
        model = train_qr_algorithm(
            test_statistics=y, parameters=parameters, algorithm=algorithm,
            alpha=alphas, param_dim=2, algorithm_kwargs=algorithm_kwargs,
        )
        out_path = os.path.join(models_dir, f"{name}_qr_model.cbm")
        model.save_model(out_path)
        logger.info(f"Saved QR model: {out_path}")

    logger.info("train_quantile_regression workflow completed successfully.")


if __name__ == "__main__":
    main()
