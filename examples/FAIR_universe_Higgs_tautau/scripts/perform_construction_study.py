"""
For a grid of true (mu_htautau, TES) values, throw many toys and construct
LRS and FTS confidence intervals using the trained quantile-regression
critical values (histogram model only -- the QR models were calibrated on
its LRS/FTS distribution, not NSBI's). Save the intervals, then aggregate
average length and coverage proportion per grid point and plot paired
LRS-vs-FTS boxplots as a function of mu.

Add this to the pipeline.
"""

import os

# Same reasoning as train_quantile_regression.py: force CPU (dispatch
# overhead dominates this model's tiny per-call compute) and confine each
# joblib worker to single-threaded math, since n_jobs worker processes each
# spawning a full per-core XLA/BLAS thread pool would oversubscribe the
# machine. Must be set before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import argparse
import logging
import warnings

import numpy as np
import pandas as pd
import jax
import matplotlib.pyplot as plt
import mplhep as hep
from joblib import Parallel, delayed
from catboost import CatBoostRegressor

from nsbi_common_utils.trunct import trunct
from nsbi_common_utils.quantile_regression import _select_n_jobs
from toy_study import build_model, load_config, append_result_row
from train_quantile_regression import _cap_n_jobs_by_memory

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)

# Applied only here (opt-in via inference.perform_profile_scan's `bounds`
# parameter, default None everywhere else) so the restricted-MLE TES stays
# inside the QR critical-value models' actual [-1,1] training domain --
# CatBoost doesn't extrapolate sanely past its training range, and letting
# RMLE-TES wander unbounded (as it does everywhere else) was empirically
# confirmed to cause the uneven coverage seen in the first construction run.
SCAN_BOUNDS = {"TES": (-1.0, 1.0), "JES": (-1.0, 1.0)}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Construction/coverage study: throw toys at a grid of true "
                     "(mu_htautau, TES) points, build LRS/FTS confidence intervals "
                     "from the trained QR critical values, and check coverage + "
                     "interval length away from the calibration point."
    )
    parser.add_argument(
        "--config", type=str, default="config.pipeline.yaml",
        help="Path to the main pipeline configuration file.",
    )
    parser.add_argument(
        "--n_toys", type=int, default=None,
        help="Override the config's n_toys (e.g. for a quick smoke test).",
    )
    parser.add_argument(
        "--n_jobs", type=int, default=None,
        help="Override the config's n_jobs.",
    )
    return parser.parse_args()


def load_completed(results_path):
    """Return the set of (mu_true, tes_true, toy_index) rows already present
    in results_path, so a restarted/supplemented run can skip them."""
    completed = set()
    if os.path.exists(results_path):
        with open(results_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed.add((
                    float(row["mu_true"]), float(row["tes_true"]), int(row["toy_index"]),
                ))
    return completed


# Module-level, per-process cache: mirrors train_quantile_regression.py's
# _get_cached_model, but also holds the two loaded QR models, since a joblib
# worker process services many delayed() calls and should pay the expensive
# workspace/JIT build + model-file load cost once, not once per toy.
_worker_cache = {}


def _get_cached(fit_config_path, measurement, lrs_qr_path, fts_qr_path):
    key = (fit_config_path, measurement, lrs_qr_path, fts_qr_path)
    if key not in _worker_cache:
        model = build_model(fit_config_path, measurement)
        lrs_qr = CatBoostRegressor(); lrs_qr.load_model(lrs_qr_path)
        fts_qr = CatBoostRegressor(); fts_qr.load_model(fts_qr_path)
        _worker_cache[key] = {"model": model, "lrs_qr": lrs_qr, "fts_qr": fts_qr}
    return _worker_cache[key]


def _construct_ci(scan_grid, nll, crit, true_value):
    """The accepted region is where the test statistic falls at/below the
    QR-predicted critical value; the CI is [min, max] of the accepted grid
    points (a standard grid-scan CI approximation, resolution-limited by
    scan_size). Empty acceptance -> NaN bounds, zero length, no coverage."""
    accepted = nll <= crit
    if not np.any(accepted):
        return np.nan, np.nan, 0.0, False
    lo, hi = float(scan_grid[accepted].min()), float(scan_grid[accepted].max())
    return lo, hi, hi - lo, bool(lo <= true_value <= hi)


def _process_one_toy(mu_true, tes_true, toy_index, rng_seed,
                      fit_config_path, measurement, scan_param, scan_grid,
                      fit_strategy, freeze_params, focus_cfg,
                      lrs_qr_path, fts_qr_path, results_path, fieldnames):
    """One toy at one grid point: throw it, scan LRS/FTS (with restricted
    MLE, needed to evaluate the QR models), construct both confidence
    intervals, append the result row. Runs inside a joblib worker."""
    cached = _get_cached(fit_config_path, measurement, lrs_qr_path, fts_qr_path)
    model = cached["model"]
    focus_function = trunct(a=focus_cfg["a"], b=focus_cfg["b"], df=focus_cfg["df"],
                             mu=focus_cfg["mu"], sigma=focus_cfg["sigma"])

    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]]  = mu_true
    true_param_vec[model["idx_tes"]] = tes_true

    rng = np.random.default_rng(rng_seed)
    toy = model["model"].throw_toy(true_param_vec, rng)
    model["model"].set_observed_data(**toy)

    lrs_points, lrs_nll, lrs_rmle = model["inference"].perform_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, focus_function=None, return_rmle=True,
        bounds=SCAN_BOUNDS)
    fts_points, fts_nll, fts_rmle = model["inference"].perform_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, focus_function=focus_function, return_rmle=True,
        bounds=SCAN_BOUNDS)

    lrs_crit = cached["lrs_qr"].predict(np.column_stack([scan_grid, lrs_rmle["TES"]]))
    fts_crit = cached["fts_qr"].predict(np.column_stack([scan_grid, fts_rmle["TES"]]))

    lrs_lo, lrs_hi, lrs_len, lrs_cov = _construct_ci(lrs_points, lrs_nll, lrs_crit, mu_true)
    fts_lo, fts_hi, fts_len, fts_cov = _construct_ci(fts_points, fts_nll, fts_crit, mu_true)

    row = {
        "mu_true": mu_true, "tes_true": tes_true, "toy_index": toy_index,
        "lrs_lower": lrs_lo, "lrs_upper": lrs_hi, "lrs_length": lrs_len, "lrs_covered": lrs_cov,
        "fts_lower": fts_lo, "fts_upper": fts_hi, "fts_length": fts_len, "fts_covered": fts_cov,
    }
    append_result_row(results_path, row, fieldnames)


def save_boxplot(summary, mu_values, value_col_lrs, value_col_fts, ylabel,
                  plots_dir, output_name, reference_line=None, ylim=None):
    """Paired LRS-vs-FTS boxplot as a function of mu, boxing the spread
    across TES (from the per-(mu,tes) summary table) at each mu tick."""
    os.makedirs(plots_dir, exist_ok=True)

    lrs_data = [summary.loc[np.isclose(summary["mu_true"], mu), value_col_lrs].values for mu in mu_values]
    fts_data = [summary.loc[np.isclose(summary["mu_true"], mu), value_col_fts].values for mu in mu_values]

    positions_lrs = np.arange(len(mu_values)) * 3
    positions_fts = positions_lrs + 1

    fig, ax = plt.subplots(figsize=(14, 7))
    bp_lrs = ax.boxplot(lrs_data, positions=positions_lrs, widths=0.8, patch_artist=True)
    bp_fts = ax.boxplot(fts_data, positions=positions_fts, widths=0.8, patch_artist=True)
    for box in bp_lrs["boxes"]:
        box.set_facecolor("black")
    for box in bp_fts["boxes"]:
        box.set_facecolor("crimson")

    if reference_line is not None:
        ax.axhline(reference_line, color="gray", linestyle=":", linewidth=2)

    if ylim is not None:
        bottom, top = ylim
        ax.set_ylim(bottom=bottom if bottom is not None else ax.get_ylim()[0],
                    top=top if top is not None else ax.get_ylim()[1])

    ax.set_xticks(positions_lrs + 0.5)
    ax.set_xticklabels([f"{mu:.1f}" for mu in mu_values])
    ax.set_xlabel(r"$\mu_{h\tau\tau}$ (true)", fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.legend([bp_lrs["boxes"][0], bp_fts["boxes"][0]], ["LRS", "FTS"], fontsize=14, frameon=False)

    hep.atlas.label(data=False, label="Internal", loc=0, ax=ax)
    fig.tight_layout()

    out_path = os.path.join(plots_dir, output_name)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")


def main():
    args = parse_args()
    config_workflow = load_config(args.config)["construction_study"]

    seed          = config_workflow["seed"]
    n_toys        = args.n_toys if args.n_toys is not None else config_workflow["n_toys"]
    fit_strategy  = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    mu_grid       = config_workflow["grid"]["mu_htautau"]
    tes_grid      = config_workflow["grid"]["TES"]
    measurement   = config_workflow["measurement"]
    fit_config_path = config_workflow["histogram_fit_config"]

    ts_config    = config_workflow["test_statistics"]
    scan_param   = ts_config["scan_parameter"]
    scan_range   = tuple(ts_config["scan_range"])
    scan_size    = ts_config["scan_size"]
    scan_grid    = np.linspace(scan_range[0], scan_range[1], scan_size)
    focus_cfg    = ts_config["focus"]

    lrs_qr_path  = config_workflow["qr_models"]["lrs_path"]
    fts_qr_path  = config_workflow["qr_models"]["fts_path"]

    results_path = config_workflow["output"]["results_path"]
    summary_path = config_workflow["output"]["summary_path"]
    plots_dir    = config_workflow["output"]["plots_dir"]

    n_jobs_config = args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2)
    n_jobs        = _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config))
    logger.info(f"Resolved n_jobs={n_jobs} (from config/CLI value {n_jobs_config})")

    grid_points = [(mu, tes) for mu in mu_grid for tes in tes_grid]
    n_total     = len(grid_points) * n_toys
    child_seeds = np.random.SeedSequence(seed).spawn(n_total)

    completed = load_completed(results_path)
    fieldnames = [
        "mu_true", "tes_true", "toy_index",
        "lrs_lower", "lrs_upper", "lrs_length", "lrs_covered",
        "fts_lower", "fts_upper", "fts_length", "fts_covered",
    ]

    logger.info(f"Grid: {len(grid_points)} points x {n_toys} toys = {n_total} total toys")
    if completed:
        logger.info(f"Resuming: {len(completed)} (grid point, toy) results already recorded, will be skipped")

    tasks = []
    flat_counter = 0
    for mu_true, tes_true in grid_points:
        for toy_index in range(n_toys):
            rng_seed = child_seeds[flat_counter]
            flat_counter += 1
            if (mu_true, tes_true, toy_index) in completed:
                continue
            tasks.append((mu_true, tes_true, toy_index, rng_seed))

    logger.info(f"{len(tasks)}/{n_total} toys to process")

    if tasks:
        Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
            delayed(_process_one_toy)(
                mu_true, tes_true, toy_index, rng_seed,
                fit_config_path, measurement, scan_param, scan_grid,
                fit_strategy, freeze_params, focus_cfg,
                lrs_qr_path, fts_qr_path, results_path, fieldnames,
            )
            for mu_true, tes_true, toy_index, rng_seed in tasks
        )

    logger.info("All toys complete. Aggregating summary statistics.")
    df = pd.read_csv(results_path)
    summary = df.groupby(["mu_true", "tes_true"]).agg(
        lrs_avg_length=("lrs_length", "mean"),
        lrs_coverage=("lrs_covered", "mean"),
        fts_avg_length=("fts_length", "mean"),
        fts_coverage=("fts_covered", "mean"),
        n_toys=("toy_index", "count"),
    ).reset_index()
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}")

    logger.info("Generating boxplots.")
    target_coverage = load_config(args.config)["train_quantile_regression"]["quantile_regression"]["alpha"]
    save_boxplot(
        summary, mu_grid, "lrs_avg_length", "fts_avg_length",
        ylabel="Average CI length", plots_dir=plots_dir, output_name="length_boxplot.png",
        ylim=(0, None),
    )
    save_boxplot(
        summary, mu_grid, "lrs_coverage", "fts_coverage",
        ylabel="Coverage proportion", plots_dir=plots_dir, output_name="coverage_boxplot.png",
        reference_line=target_coverage, ylim=(0, 1),
    )

    logger.info("Construction study workflow completed successfully.")


if __name__ == "__main__":
    main()
