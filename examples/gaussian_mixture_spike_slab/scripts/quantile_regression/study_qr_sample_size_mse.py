"""QR training-size vs. accuracy study (histogram model only): trains QR
models at a log-spaced range of training-set sizes -- subsampled from
train_quantile_regression.py's own pool, not re-thrown -- and reports mean
squared error against a HELDOUT-MC empirical ground truth (not another QR
model's prediction) at a small grid of (mu, nu) points.

A real pipeline stage: run automatically by run_binned_pipeline.sh
immediately after perform_construction_study.py.

Methodology
-----------
1. For each (mu, nu) in `heldout.grid`, throw `heldout.n_toys` independent
   toys at that true point, compute LRS at its own null hypothesis
   (mu_true) for each toy (mirroring exactly how train_quantile_regression.py's
   pool itself is built), and take the empirical alpha-quantile of those
   values as the ground-truth critical value at that point. This is a
   direct Monte Carlo estimate, not another QR model's prediction.
2. For each n_samples in a log-spaced integer sweep, subsample that many
   rows from the existing QR pool (output/train_quantile_regression/samples.csv),
   train one QR model on the subsample (reusing
   train_quantile_regression.py's own train_qr_algorithm call path), and
   predict its critical value at every heldout grid point.
3. MSE at that n_samples = mean squared error between the QR-predicted and
   heldout-empirical critical values, averaged over the grid.
"""

import os
import sys

# Histogram-only script -- force CPU (same reasoning as
# train_quantile_regression.py/perform_construction_study.py for the
# histogram model's tiny per-call compute). Must be set before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mplhep as hep
import yaml
from joblib import Parallel, delayed

from nsbi_common_utils.quantile_regression import train_qr_algorithm
# Shared modules (toy_study, ...) live one level up, in scripts/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from train_quantile_regression import _get_cached_model, _build_statistics, SCAN_BOUNDS

import gmm_analytic

hep.style.use(hep.style.ATLAS)

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="QR training-size vs. MSE study: sweep QR training-set size "
                     "(subsampled from the existing pool) and report MSE against a "
                     "heldout-MC empirical critical value at a small (mu, nu) grid."
    )
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _throw_and_evaluate_lrs(mu_true, nu_true, rng_seed, fit_config_path, measurement,
                             scan_param, scan_grid, fit_strategy, freeze_params):
    """Throw one toy at (mu_true, nu_true) and return LRS evaluated at its
    own null hypothesis (mu_true) -- exactly what train_quantile_regression.py's
    pool contains, so the heldout ground truth is on the same footing as the
    QR training data."""
    model = _get_cached_model(fit_config_path, measurement)
    statistics = _build_statistics({"LRS": None})

    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]] = mu_true
    true_param_vec[model["idx_nu"]] = gmm_analytic.pull_from_nu(nu_true)

    rng = np.random.default_rng(rng_seed)
    toy = model["model"].throw_toy(true_param_vec, rng)
    model["model"].set_observed_data(**toy)

    _, stat_values = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, statistics=statistics, nullHypothesis=mu_true,
        bounds=SCAN_BOUNDS)
    return float(stat_values["LRS"])


def main():
    args = parse_args()
    full_config = load_config(args.config)
    cw = full_config["qr_sample_size_study"]

    fit_config_path = cw["histogram_fit_config"]
    measurement = cw["measurement"]
    pool_path = cw["pool_path"]
    seed = cw["seed"]
    fit_strategy = cw.get("fit_strategy", 2)
    freeze_params = cw.get("freeze_params", [])

    ts_config = cw["test_statistics"]
    scan_param = ts_config["scan_parameter"]
    scan_range = tuple(ts_config["scan_range"])
    scan_grid = np.linspace(scan_range[0], scan_range[1], ts_config["scan_size"])

    qr_cfg = cw["quantile_regression"]
    alpha = qr_cfg["alpha_levels"][0]["alpha"]  # 1-sigma, LRS only (see module docstring)

    heldout_cfg = cw["heldout"]
    n_heldout_toys = heldout_cfg["n_toys"]
    heldout_grid = [(mu, nu) for mu in heldout_cfg["grid"]["mu"] for nu in heldout_cfg["grid"]["nu"]]

    results_path = cw["output"]["results_path"]
    plots_dir = cw["output"]["plots_dir"]
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # --- Step 1: heldout-MC empirical ground truth, once, independent of
    # the training-size sweep below.
    logger.info(f"Throwing {n_heldout_toys} heldout toys per grid point "
                f"({len(heldout_grid)} points) for the empirical ground truth.")
    heldout_seeds = np.random.SeedSequence([seed, 1]).spawn(len(heldout_grid) * n_heldout_toys)
    empirical_crit = {}
    flat = 0
    for (mu_true, nu_true) in heldout_grid:
        seeds_here = heldout_seeds[flat: flat + n_heldout_toys]
        flat += n_heldout_toys
        values = Parallel(n_jobs=-2, backend="loky")(
            delayed(_throw_and_evaluate_lrs)(
                mu_true, nu_true, s, fit_config_path, measurement,
                scan_param, scan_grid, fit_strategy, freeze_params)
            for s in seeds_here
        )
        empirical_crit[(mu_true, nu_true)] = float(np.quantile(values, alpha))
        logger.info(f"  (mu={mu_true}, nu={nu_true}): empirical {alpha}-quantile LRS = "
                    f"{empirical_crit[(mu_true, nu_true)]:.4f}")

    # --- Step 2: n_samples sweep, subsampling from the existing QR pool.
    pool = pd.read_csv(pool_path)
    logger.info(f"Loaded QR pool: {len(pool)} rows from {pool_path}")

    grid_cfg = cw["n_samples_grid"]
    n_samples_list = sorted(set(
        int(n) for n in np.logspace(np.log10(grid_cfg["min"]), np.log10(grid_cfg["max"]), grid_cfg["num"])
    ))
    n_samples_list = [n for n in n_samples_list if n <= len(pool)]
    logger.info(f"n_samples sweep: {n_samples_list}")

    rng_subsample = np.random.default_rng(seed)
    rows = []
    for n_samples in n_samples_list:
        idx = rng_subsample.choice(len(pool), size=n_samples, replace=False)
        subsample = pool.iloc[idx]
        parameters = subsample[["mu_true", "nu_true"]].to_numpy()
        y = subsample["LRS_value"].to_numpy()

        # NOTE: `alpha` (bare float, not a list) -- this study only ever
        # trains a single quantile (1-sigma LRS), so it must take
        # train_qr_algorithm's scalar-alpha path (CatBoost's `Quantile`
        # loss). Passing a length-1 list instead takes the `MultiQuantile`
        # loss path, which CatBoost itself rejects for fewer than two
        # quantiles ("Parameter alpha should contain at least two
        # quantiles") -- see KNOWN_ISSUES.md.
        qr_model = train_qr_algorithm(
            test_statistics=y, parameters=parameters,
            algorithm=qr_cfg["algorithm"], alpha=alpha, param_dim=2,
            algorithm_kwargs=qr_cfg.get("algorithm_kwargs", {}))

        squared_errors = []
        for (mu_true, nu_true), true_crit in empirical_crit.items():
            # A single-quantile (`Quantile` loss) CatBoost regressor's
            # predict() returns a 1D array (one value per row), unlike the
            # 2D (n_rows, n_alpha) array `MultiQuantile` produces.
            pred = float(qr_model.predict(np.array([[mu_true, nu_true]]))[0])
            squared_errors.append((pred - true_crit) ** 2)
        mse = float(np.mean(squared_errors))
        rows.append({"n_samples": n_samples, "mse": mse})
        logger.info(f"n_samples={n_samples:6d}: MSE={mse:.6f}")

    results = pd.DataFrame(rows)
    results.to_csv(results_path, index=False)
    logger.info(f"Saved {results_path}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(results["n_samples"], results["mse"], marker="o")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("QR training set size (n_samples)")
    ax.set_ylabel("MSE (LRS critical value, vs. heldout-MC ground truth)")
    hep.atlas.label(data=False, label="Internal", loc=0, ax=ax)
    fig.tight_layout()
    out_path = os.path.join(plots_dir, "mse_vs_n_samples.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out_path}")

    logger.info("study_qr_sample_size_mse workflow completed successfully.")


if __name__ == "__main__":
    main()
