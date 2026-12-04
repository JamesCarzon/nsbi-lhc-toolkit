"""Cutoff comparison vs. sample size (histogram model): high-statistics Monte Carlo quantiles of
every QR statistic (LRS + the 16 FTS focus configs) against the asymptotic cutoffs -- wide focus
(C_A), Gaussian product (C_B) and Asimov width (C_S) -- and against quantile regression.

Run via run_sample_size_scaling.py (never directly -- same loky per-worker-cache reason as
../quantile_regression/run_construction_study.py). Config: `sample_size_scaling_study`, with the
statistics, scan grid, nuisance bounds and confidence levels taken from train_quantile_regression
so every statistic is exactly the one the QR models were trained on.

Toy stage. For each yield scale k (every histogram yield scaled by k, toy_study.build_model's
yield_scale; k = 1 is 1050 events) and each true (mu, nu) of the grid, throws n_toys toys from the
scaled model and, per toy, runs one profile scan over the QR scan grid and records
  - every statistic at the true mu (each grid mu is a scan point, checked at startup),
  - log J_e at the truth and at (mu_true, nu_hat(mu_true)) (exact binned-model information,
    nsbi_common_utils.asymptotics), nu_hat(mu_true) in physical units (the QR feature) and mu_hat,
  - per FTS statistic, the Asimov-width cutoff C_S at each level and log s_A, at the truth and at
    (mu_true, nu_hat(mu_true)) (asymptotics.fts_cutoffs_asimov on the scan grid, profile within
    SCAN_BOUNDS; columns cutoff_comparison.asimov_column(...) and {name}_log_sa_{hat,true}),
appending one row to results_path. Toy t of cell c at scale index s always gets the same seed
(SeedSequence(seed).spawn(n_scales)[s].spawn(n_cells)[c].spawn(n_toys)[t]), so `scales` is
append-only, n_toys can be raised later, and a rerun resumes. Every toys*.csv next to
results_path is read as one table, so hosts can each run a --scales subset into their own
--results_path (e.g. toys_host2.csv).

Analysis stage (nsbi_common_utils.cutoff_comparison): per (scale, mu, nu, statistic, level), the MC
quantile and each method's quantile estimate at the truth and realised plug-in coverage; QR is the
model trained at the same scale where one exists (models, models_x2, models_x4) and, separately,
the scale-1 model at every scale. Writes summary.csv (per cell), summary_pooled.csv (pooled over
the (mu, nu) grid) and the figures.
"""
import os

# Histogram model only -- same CPU/threading setup as the QR scripts' hist runs. Must be set before
# `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gc
import csv
import glob
import argparse
import logging
import warnings

import numpy as np
import pandas as pd
import jax
import matplotlib
from joblib.externals.loky import get_reusable_executor
from concurrent.futures import as_completed
from multiprocessing import Manager
from catboost import CatBoostRegressor

from nsbi_common_utils import asymptotics, cutoff_comparison
from nsbi_common_utils.quantile_regression import _select_n_jobs
import sys
# Shared modules (toy_study, ...) live one level up, in scripts/; the QR modules this study reuses
# (train_quantile_regression, perform_construction_study) in scripts/quantile_regression/.
_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import build_model, load_config, append_result_row, load_statistics_config, yield_scale_path
from train_quantile_regression import _cap_n_jobs_by_memory, _build_statistics, SCAN_BOUNDS
from perform_construction_study import _init_worker, _MAX_CONCURRENT_BUILDS
import gmm_analytic

jax.config.update("jax_enable_x64", True)

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="MC vs. asymptotic (C_A, C_B) vs. QR cutoffs as a function of sample size.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--scales", type=float, nargs="+", default=None,
                        help="Run only these of the config's scales (seeds still follow the config's list).")
    parser.add_argument("--n_toys", type=int, default=None, help="Override the config's n_toys.")
    parser.add_argument("--n_jobs", type=int, default=None,
                        help="Override the config's n_jobs (an explicit value skips the memory cap).")
    parser.add_argument("--results_path", type=str, default=None,
                        help="Write toys here instead of the config's results_path (e.g. one file per host).")
    parser.add_argument("--analysis_only", action="store_true",
                        help="Skip the toys; summarise and plot what is already recorded.")
    return parser.parse_args()


def toy_seeds(seed, scale_index, cell_index, n_scales, n_cells, n_toys):
    """Seeds of toys 0..n_toys-1 of one cell. SeedSequence.spawn gives child i the same seed whatever
    the number of children, so these are stable under appending scales or raising n_toys."""
    scale_ss = np.random.SeedSequence(seed).spawn(n_scales)[scale_index]
    return scale_ss.spawn(n_cells)[cell_index].spawn(n_toys)


def _key(scale, mu, nu, toy_index):
    return (round(float(scale), 9), round(float(mu), 9), round(float(nu), 9), int(toy_index))


def results_files(results_path):
    """Every toys*.csv next to results_path (the configured file plus any per-host shards)."""
    root, ext = os.path.splitext(results_path)
    return sorted(set(glob.glob(f"{root}*{ext}")) | ({results_path} if os.path.exists(results_path) else set()))


def load_completed(paths):
    completed = set()
    for path in paths:
        with open(path, "r", newline="") as f:
            for row in csv.DictReader(f):
                completed.add(_key(row["scale"], row["mu_true"], row["nu_true"], row["toy_index"]))
    return completed


_worker_model_cache = {}


def _get_cached_model(fit_config_path, measurement, scale):
    """Per-worker model at the current scale only (tasks are submitted scale by scale, so each worker
    rebuilds about once per scale; keeping every scale's model would multiply worker memory). First
    builds are gated by perform_construction_study's _build_semaphore, set by its _init_worker."""
    key = (fit_config_path, measurement, scale)
    if key not in _worker_model_cache:
        _worker_model_cache.clear()
        gc.collect()
        import perform_construction_study as _pcs
        if _pcs._build_semaphore is not None:
            with _pcs._build_semaphore:
                _worker_model_cache[key] = build_model(fit_config_path, measurement, yield_scale=scale)
        else:
            _worker_model_cache[key] = build_model(fit_config_path, measurement, yield_scale=scale)
    return _worker_model_cache[key]


def _process_one_toy(scale, mu_true, nu_true, toy_index, rng_seed,
                     fit_config_path, measurement, scan_param, scan_grid,
                     fit_strategy, freeze_params, statistics_cfg, alpha_levels,
                     results_path, fieldnames):
    """Throw one toy at (mu_true, nu_true) from the scale-k model, scan every statistic in one
    perform_multi_profile_scan call, and append its row (see module docstring)."""
    model = _get_cached_model(fit_config_path, measurement, scale)
    statistics = _build_statistics(statistics_cfg)

    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]] = mu_true
    true_param_vec[model["idx_nu"]] = gmm_analytic.pull_from_nu(nu_true)

    rng = np.random.default_rng(rng_seed)
    toy = model["model"].throw_toy(true_param_vec, rng)
    model["model"].set_observed_data(**toy)

    scan_points, stat_values, rmle = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, statistics=statistics, return_rmle=True, bounds=SCAN_BOUNDS)

    idx = int(np.argmin(np.abs(scan_points - mu_true)))
    theta_hat = np.array([rmle[name][idx] for name in model["list_params"]])
    log_je_hat, log_je_true = np.log(asymptotics.effective_information(
        asymptotics.expected_information(model["model"], np.stack([theta_hat, true_param_vec])), model["idx_mu"]))

    row = {"scale": scale, "mu_true": mu_true, "nu_true": nu_true, "toy_index": toy_index,
           "mu_hat": float(scan_points[np.argmin(stat_values["LRS"])]) if "LRS" in stat_values else np.nan,
           "nu_hat_null": float(gmm_analytic.nu_from_pull(theta_hat[model["idx_nu"]])),
           "log_je_hat": float(log_je_hat), "log_je_true": float(log_je_true)}
    for name, values in stat_values.items():
        row[f"{name}_at_null"] = float(values[idx])
    # C_S at (mu_true, nu_hat(mu_true)) and at the truth: rows 0 and 1.
    fts = {name: f for name, f in statistics.items() if f is not None}
    cs, details, _ = asymptotics.fts_cutoffs_asimov(
        model["model"], np.stack([theta_hat, true_param_vec]), scan_grid, fts,
        [lvl["alpha"] for lvl in alpha_levels], model["idx_mu"], bounds=SCAN_BOUNDS, return_details=True)
    for name in fts:
        for j, point in enumerate(("hat", "true")):
            row[f"{name}_log_sa_{point}"] = float(np.log(details[name]["s_A"][j]))
            for lvl in alpha_levels:
                row[cutoff_comparison.asimov_column(name, lvl["sigma"], point)] = float(cs[float(lvl["alpha"])][name][j])
    append_result_row(results_path, row, fieldnames)


def make_qr_predict(qr_models_dir):
    """cutoff_comparison's QR callback: "QR" uses the models trained at the toy's scale
    (qr_models_dir, or qr_models_dir + "_x{k}"), "QR_nominal" the scale-1 models; features are
    (mu, nu) with nu in physical units. Returns None where no model exists."""
    cache = {}

    def load(scale, name, sigma):
        key = (scale, name, sigma)
        if key not in cache:
            path = os.path.join(yield_scale_path(qr_models_dir, scale), f"{name}_{sigma}sigma_qr_model.cbm")
            if os.path.exists(path):
                cache[key] = CatBoostRegressor()
                cache[key].load_model(path)
            else:
                cache[key] = None
        return cache[key]

    def predict(method, scale, name, sigma, mu, nu):
        qr = load(scale if method == "QR" else 1.0, name, sigma)
        return None if qr is None else qr.predict(np.column_stack([mu, nu]))

    return predict


def run_analysis(results_path, statistics_cfg, alpha_levels, cfg):
    paths = results_files(results_path)
    if not paths:
        logger.warning(f"No toys recorded at {results_path}; nothing to analyse.")
        return
    toys = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    toys = toys.drop_duplicates(subset=["scale", "mu_true", "nu_true", "toy_index"])
    logger.info(f"Analysing {len(toys)} toys from {len(paths)} file(s).")

    summary = cutoff_comparison.summarize(toys, statistics_cfg, alpha_levels,
                                          qr_predict=make_qr_predict(cfg["qr_models_dir"]),
                                          n_boot=cfg.get("n_boot", 200), seed=cfg["seed"])
    pooled = cutoff_comparison.pool(summary, seed=cfg["seed"])
    summary_path = cfg["output"]["summary_path"]
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, index=False)
    pooled_path = os.path.join(os.path.dirname(summary_path), "summary_pooled.csv")
    pooled.to_csv(pooled_path, index=False)
    logger.info(f"Saved {summary_path} and {pooled_path}.")

    n_dropped = summary.groupby(["scale", "statistic"])["n_dropped"].max()
    if n_dropped.any():
        logger.warning(f"Non-finite toys dropped (max per cell):\n{n_dropped[n_dropped > 0]}")

    matplotlib.rcdefaults()  # train_quantile_regression switches the global style to mplhep's on import
    scales = sorted(summary["scale"].unique())
    cutoff_comparison.make_figures(summary, pooled, cfg["output"]["plots_dir"],
                                   cutoff_scales=sorted({scales[0], 1.0, scales[-1]}),
                                   nominal_rate=cfg.get("nominal_rate"))
    logger.info(f"Saved figures to {cfg['output']['plots_dir']}.")


def main():
    args = parse_args()
    full_config = load_config(args.config)
    cfg = full_config["sample_size_scaling_study"]
    qr_cfg = full_config["train_quantile_regression"]

    ts_config = qr_cfg["test_statistics"]
    scan_param = ts_config["scan_parameter"]
    scan_grid = np.linspace(ts_config["scan_range"][0], ts_config["scan_range"][1], ts_config["scan_size"])
    statistics_cfg = load_statistics_config(ts_config)
    alpha_levels = qr_cfg["quantile_regression"]["alpha_levels"]

    mu_grid, nu_grid = cfg["grid"]["mu"], cfg["grid"]["nu"]
    off_grid = [mu for mu in mu_grid if np.min(np.abs(scan_grid - mu)) > 1e-9]
    if off_grid:
        raise ValueError(f"grid.mu values {off_grid} are not points of the QR scan grid "
                         f"({ts_config['scan_size']} points on {ts_config['scan_range']}).")

    results_path = args.results_path or cfg["output"]["results_path"]
    if args.analysis_only:
        run_analysis(results_path, statistics_cfg, alpha_levels, cfg)
        return

    scales = cfg["scales"]
    selected = scales if args.scales is None else [s for s in scales if any(np.isclose(s, args.scales))]
    if args.scales is not None and len(selected) != len(args.scales):
        raise ValueError(f"--scales {args.scales} must all be in the config's scales {scales}.")
    n_toys = args.n_toys if args.n_toys is not None else cfg["n_toys"]
    cells = [(mu, nu) for mu in mu_grid for nu in nu_grid]
    fieldnames = ["scale", "mu_true", "nu_true", "toy_index", "mu_hat", "nu_hat_null",
                  "log_je_hat", "log_je_true"] + [f"{name}_at_null" for name in statistics_cfg]
    for name, focus in statistics_cfg.items():
        if focus is not None:
            fieldnames += [f"{name}_log_sa_hat", f"{name}_log_sa_true"] + [
                cutoff_comparison.asimov_column(name, lvl["sigma"], point)
                for point in ("hat", "true") for lvl in alpha_levels]

    completed = load_completed(results_files(results_path))
    tasks = []
    for scale_i, scale in enumerate(scales):
        if scale not in selected:
            continue
        for cell_i, (mu, nu) in enumerate(cells):
            seeds = toy_seeds(cfg["seed"], scale_i, cell_i, len(scales), len(cells), n_toys)
            tasks += [(scale, mu, nu, t, seeds[t]) for t in range(n_toys) if _key(scale, mu, nu, t) not in completed]
    logger.info(f"{len(selected)} scales x {len(cells)} (mu, nu) cells x {n_toys} toys; "
                f"{len(tasks)} to run ({len(completed)} already recorded).")

    if tasks:
        n_jobs_config = args.n_jobs if args.n_jobs is not None else cfg.get("n_jobs", -2)
        n_jobs = _select_n_jobs(n_jobs_config) if args.n_jobs is not None else _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config))
        logger.info(f"Resolved n_jobs={n_jobs}")
        # Driven through get_reusable_executor (not joblib.Parallel) for loky's `initializer` hook:
        # perform_construction_study._init_worker sets the build semaphore and raises loky's
        # memory-leak threshold past the one-time model build.
        with Manager() as manager:
            build_semaphore = manager.Semaphore(_MAX_CONCURRENT_BUILDS)
            executor = get_reusable_executor(max_workers=n_jobs, initializer=_init_worker,
                                             initargs=(build_semaphore,), reuse=True)
            futures = [
                executor.submit(_process_one_toy, scale, mu, nu, t, seed,
                                cfg["histogram_fit_config"], cfg["measurement"], scan_param, scan_grid,
                                cfg.get("fit_strategy", 2), cfg.get("freeze_params", []), statistics_cfg,
                                alpha_levels, results_path, fieldnames)
                for scale, mu, nu, t, seed in tasks
            ]
            for n_done, future in enumerate(as_completed(futures), start=1):
                future.result()
                if n_done % 500 == 0 or n_done == len(futures):
                    logger.info(f"Completed {n_done}/{len(futures)} toys")

    run_analysis(results_path, statistics_cfg, alpha_levels, cfg)


if __name__ == "__main__":
    main()
