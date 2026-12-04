"""Asymptotic-quantile accuracy vs. sample size (TODO.txt), for the real
Higgs-tautau construction-study pipeline.

For a sweep of overall sample-size scale factors (a fraction of the nominal
dataset size) and a grid of true (mu_htautau, TES) points, throws many toys
per cell and compares each FTS statistic's Monte-Carlo quantile Q_MC against
the eq.-9-style asymptotic plug-in cutoff Q_eq9:

    Q_eq9 = chi2_crit + log(2*pi) - log J_e + 2 * log(f(mu0))

where `f` is the focus density and J_e the effective Fisher information of
mu_htautau at (mu0, nuisances_hat(mu0)): the exact expected information of
the binned model (nsbi_common_utils.asymptotics), profiled over every
nuisance parameter, at each toy's restricted MLE at mu0. log J_e is averaged
over the cell's toys, as in gaussian_mixture_spike_slab's
scripts/asymptotic/sample_size_scaling.py.

The sample size is changed by scaling every binned yield of the workspace
(workspace_builder.scale_workspace, via toy_study.build_model's yield_scale),
so the fitted model expects the scaled yields and each toy is thrown from
that same scaled model. (Scaling only the thrown toy, via throw_toy's
`scale`, would fit scaled data with a nominal-yield model.)

Tracks the set-level relative MSE mean((Q_MC - Q_eq9)^2) / mean(Q_MC^2)
(pooled over the true (mu, TES) grid and both confidence levels) as a
function of sample size, for every FTS focus config from
solve_focus_scales.py / config.pipeline.yaml, and plots the result as a
(std x df) grid of RelMSE-vs-sample-size curves.

Also records, per toy and FTS statistic, the Asimov-width cutoff C_S ("New cutoff" note,
asymptotics.fts_cutoffs_asimov) at both levels and log s_A, at the truth and at (mu0,
nuisances_hat(mu0)) (columns cutoff_comparison.asimov_column(...) and {name}_log_sa_{hat,true}). Its
RelMSE uses C_S at the truth, and is drawn next to Q_eq9's in the figure.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gc
import re
import csv
import argparse
import logging
import warnings

import numpy as np
import pandas as pd
import jax
import matplotlib.pyplot as plt
import mplhep as hep
from joblib.externals.loky import get_reusable_executor
from concurrent.futures import as_completed
from multiprocessing import Manager
from scipy import stats

from nsbi_common_utils import asymptotics, cutoff_comparison
from nsbi_common_utils.trunct import trunct
from nsbi_common_utils.quantile_regression import _select_n_jobs
import sys
# Shared modules (toy_study, ...) live one level up, in scripts/; the QR modules this study reuses
# (train_quantile_regression, perform_construction_study) in scripts/quantile_regression/.
_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import (build_model, load_config, append_result_row, load_statistics_config, load_scan_bounds,
                       check_toy_fit_consistency, SCAN_BOUNDS)
from train_quantile_regression import _cap_n_jobs_by_memory, _build_statistics
from perform_construction_study import _init_worker, _MAX_CONCURRENT_BUILDS
from solve_focus_scales import STD_GRID, DF_GRID

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)

_NAME_RE = re.compile(r"^FTS_std(?P<std>[0-9.]+)_df(?P<df>[0-9.]+|inf)$")


def _parse_name(name):
    """'FTS_std0.25_df10' -> (0.25, 10.0); 'FTS_std0.25_dfinf' -> (0.25, inf)."""
    m = _NAME_RE.match(name)
    std = float(m.group("std"))
    df = np.inf if m.group("df") == "inf" else float(m.group("df"))
    return std, df


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep sample size and compare Monte-Carlo FTS quantiles against "
                     "the asymptotic eq.-9 plug-in cutoff, for the real Higgs pipeline."
    )
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--n_toys", type=int, default=None, help="Override config's n_toys.")
    parser.add_argument("--n_jobs", type=int, default=None, help="Override config's n_jobs.")
    return parser.parse_args()


def load_completed(results_path):
    completed = set()
    if os.path.exists(results_path):
        with open(results_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed.add((
                    float(row["scale"]), float(row["mu_true"]), float(row["tes_true"]), int(row["toy_index"]),
                ))
    return completed


_worker_model_cache = {}


def _get_cached_model(fit_config_path, measurement, scale):
    """Per-worker-process cache, like perform_construction_study.py's
    _get_cached. Gates first-time builds through perform_construction_study's
    own _build_semaphore (set once per worker by _init_worker, the same loky
    `initializer` used there) -- necessary because this module is imported
    by run_sample_size_scaling.py (never run directly, for the
    same by-name-module-caching reason documented in run_construction_study.py),
    so functions defined here ARE picklable/cacheable by reference across
    loky's persistent workers, but the loky-level fix for its own
    memory-leak-detection heuristic mistaking this one-time ~2GB build for a
    leak (_init_worker raising _MAX_MEMORY_LEAK_SIZE) still has to happen via
    that same initializer.

    Holds one model per worker, the one at the current `scale`: each scale
    needs its own (yield-scaled) model, tasks are submitted scale by scale,
    and keeping every scale's ~2GB model alive would multiply worker memory
    by the number of scales."""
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


def _process_one_toy(scale, mu_true, tes_true, toy_index, rng_seed,
                      fit_config_path, measurement, scan_param, scan_grid,
                      fit_strategy, freeze_params, statistics_cfg,
                      results_path, fieldnames, bounds=SCAN_BOUNDS):
    """One toy at one (scale, mu_true, tes_true) cell: throw it from the
    yield-scaled model, scan every configured statistic in one
    perform_multi_profile_scan call, record each statistic's value at the
    toy's own true mu (the null-hypothesis value Q_MC is built from) plus
    log J_e at the restricted MLE there (the eq.-9 information -- see module
    docstring)."""
    model = _get_cached_model(fit_config_path, measurement, scale)
    statistics = _build_statistics(statistics_cfg)

    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]] = mu_true
    true_param_vec[model["idx_tes"]] = tes_true
    check_toy_fit_consistency(model, true_param_vec, freeze_params, bounds)

    rng = np.random.default_rng(rng_seed)
    toy = model["model"].throw_toy(true_param_vec, rng)
    model["model"].set_observed_data(**toy)

    scan_points, stat_values, rmle = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, statistics=statistics, return_rmle=True,
        bounds=bounds)

    idx = int(np.argmin(np.abs(scan_points - mu_true)))
    theta_hat = np.array([rmle[name][idx] for name in model["list_params"]])
    log_je = float(np.log(asymptotics.effective_information(
        asymptotics.expected_information(model["model"], theta_hat), model["idx_mu"])))

    row = {"scale": scale, "mu_true": mu_true, "tes_true": tes_true, "toy_index": toy_index,
           "log_je": log_je}
    for name, values in stat_values.items():
        row[f"{name}_at_null"] = float(values[idx])
    # C_S at (mu0, nuisances_hat(mu0)) and at the truth: rows 0 and 1.
    fts = {name: f for name, f in statistics.items() if f is not None}
    cs, details, _ = asymptotics.fts_cutoffs_asimov(
        model["model"], np.stack([theta_hat, true_param_vec]), scan_grid, fts,
        [lvl["alpha"] for lvl in ALPHA_LEVELS], model["idx_mu"], bounds=bounds, return_details=True)
    for name in fts:
        for j, point in enumerate(("hat", "true")):
            row[f"{name}_log_sa_{point}"] = float(np.log(details[name]["s_A"][j]))
            for lvl in ALPHA_LEVELS:
                row[cutoff_comparison.asimov_column(name, lvl["sigma"], point)] = float(cs[lvl["alpha"]][name][j])
    append_result_row(results_path, row, fieldnames)


CHI2_CRIT = {1: 1.0, 2: 4.0}
ALPHA_LEVELS = [{"sigma": sigma, "alpha": float(stats.chi2.cdf(c, 1))} for sigma, c in CHI2_CRIT.items()]


def compute_relmse(df, statistics_cfg):
    """Per (scale, name, method) set-level relative MSE, pooled over the true
    (mu, TES) grid and both confidence levels -- mirrors the toy validation
    script's set_level_rel_mse: Q crosses 0 so a pointwise ratio isn't
    meaningful, only the pooled ratio of MSEs is. Methods: "A" (Q_eq9) and,
    where the toys have the columns, "S" (C_S at the truth)."""
    fts_names = [name for name in statistics_cfg if name != "LRS"]
    rows = []
    for scale, df_scale in df.groupby("scale"):
        cell = df_scale.groupby(["mu_true", "tes_true"])
        log_je = cell["log_je"].mean()  # indexed by (mu_true, tes_true)

        for name in fts_names:
            focus = trunct(**statistics_cfg[name])
            has_cs = all(cutoff_comparison.asimov_column(name, sigma, "true") in df_scale for sigma in CHI2_CRIT)
            sq_errs, cs_sq_errs, mc_sqs = [], [], []
            for (mu_true, tes_true), group in cell:
                f0 = focus.pdf(mu_true)
                for sigma, chi2_crit in CHI2_CRIT.items():
                    q_mc = np.quantile(group[f"{name}_at_null"], stats.chi2.cdf(chi2_crit, 1))
                    q_eq9 = chi2_crit + np.log(2 * np.pi) - log_je.loc[(mu_true, tes_true)] + 2 * np.log(f0)
                    sq_errs.append((q_mc - q_eq9) ** 2)
                    mc_sqs.append(q_mc ** 2)
                    if has_cs:
                        q_cs = float(group[cutoff_comparison.asimov_column(name, sigma, "true")].iloc[0])
                        cs_sq_errs.append((q_mc - q_cs) ** 2)
            std, df_focus = _parse_name(name)
            rows.append({"scale": scale, "name": name, "std": std, "df": df_focus, "method": "A",
                         "rel_mse": float(np.mean(sq_errs) / np.mean(mc_sqs))})
            if has_cs:
                rows.append({"scale": scale, "name": name, "std": std, "df": df_focus, "method": "S",
                             "rel_mse": float(np.mean(cs_sq_errs) / np.mean(mc_sqs))})
    return pd.DataFrame(rows)


def make_figure(relmse, out_path):
    fig, axes = plt.subplots(len(STD_GRID), len(DF_GRID),
                              figsize=(3.5 * len(DF_GRID), 3.0 * len(STD_GRID)),
                              sharex=True, sharey=True)
    for r, std in enumerate(STD_GRID):
        for c, df_focus in enumerate(DF_GRID):
            ax = axes[r, c]
            for method, label in (("A", r"$Q_{eq9}$ ($C_A$)"), ("S", r"$C_S$ (Asimov width)")):
                sel = relmse[(relmse["std"] == std) & (relmse["df"] == df_focus)
                             & (relmse["method"] == method)].sort_values("scale")
                if len(sel):
                    style = cutoff_comparison.METHOD_STYLE[method]
                    ax.plot(sel["scale"], sel["rel_mse"], color=style["color"], linestyle=style["linestyle"],
                            marker="o", markersize=3, label=label)
            ax.set_xscale("log")
            ax.set_yscale("log")
            if r == 0:
                ax.set_title(f"df={'inf' if np.isinf(df_focus) else df_focus}", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"std={std}\nRelMSE", fontsize=9)
            if r == len(STD_GRID) - 1:
                ax.set_xlabel("sample-size scale", fontsize=9)
    fig.suptitle(r"Relative MSE of asymptotic cutoffs vs. $Q_{MC}$ vs. sample size (Higgs-tautau)", fontsize=12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")


def main():
    args = parse_args()
    config_workflow = load_config(args.config)["sample_size_scaling_study"]
    bounds = load_scan_bounds(load_config(args.config)["construction_study"])
    logger.info(f"Profile bounds: {bounds}")

    seed = config_workflow["seed"]
    n_toys = args.n_toys if args.n_toys is not None else config_workflow["n_toys"]
    fit_strategy = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    scales = config_workflow["scales"]
    mu_grid = config_workflow["grid"]["mu_htautau"]
    tes_grid = config_workflow["grid"]["TES"]
    measurement = config_workflow["measurement"]
    fit_config_path = config_workflow["histogram_fit_config"]

    ts_config = config_workflow["test_statistics"]
    scan_param = ts_config["scan_parameter"]
    scan_range = tuple(ts_config["scan_range"])
    scan_size = ts_config["scan_size"]
    scan_grid = np.linspace(scan_range[0], scan_range[1], scan_size)
    statistics_cfg = load_statistics_config(ts_config)
    statistic_names = list(statistics_cfg)

    results_path = config_workflow["output"]["results_path"]
    plots_dir = config_workflow["output"]["plots_dir"]

    n_jobs_config = args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2)
    if args.n_jobs is not None:
        n_jobs = _select_n_jobs(n_jobs_config)
    else:
        n_jobs = _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config))
    logger.info(f"Resolved n_jobs={n_jobs}")

    grid_points = [(mu, tes) for mu in mu_grid for tes in tes_grid]
    tasks_all = [(scale, mu, tes) for scale in scales for mu, tes in grid_points]
    n_total = len(tasks_all) * n_toys
    child_seeds = np.random.SeedSequence(seed).spawn(n_total)

    completed = load_completed(results_path)
    fieldnames = ["scale", "mu_true", "tes_true", "toy_index", "log_je"] + \
        [f"{name}_at_null" for name in statistic_names]
    for name, focus in statistics_cfg.items():
        if focus is not None:
            fieldnames += [f"{name}_log_sa_hat", f"{name}_log_sa_true"] + [
                cutoff_comparison.asimov_column(name, lvl["sigma"], point)
                for point in ("hat", "true") for lvl in ALPHA_LEVELS]

    logger.info(f"Grid: {len(scales)} scales x {len(grid_points)} (mu,TES) points x {n_toys} toys "
                f"= {n_total} total toys")
    if completed:
        logger.info(f"Resuming: {len(completed)} results already recorded, will be skipped")

    tasks = []
    flat_counter = 0
    for scale, mu_true, tes_true in tasks_all:
        for toy_index in range(n_toys):
            rng_seed = child_seeds[flat_counter]
            flat_counter += 1
            if (scale, mu_true, tes_true, toy_index) in completed:
                continue
            tasks.append((scale, mu_true, tes_true, toy_index, rng_seed))

    logger.info(f"{len(tasks)}/{n_total} toys to process")

    if tasks:
        # Drive get_reusable_executor directly (rather than joblib.Parallel,
        # which doesn't expose loky's `initializer` hook) so every worker's
        # loky memory-leak-detection threshold gets raised past this
        # module's one-time ~2GB model build -- see perform_construction_study.py's
        # _init_worker/_build_semaphore docstrings for why that fix is
        # necessary (confirmed empirically here too: without it,
        # config_fit_histogram.yml was reopened far more often than the
        # worker count implies, each reopen rebuilding the model from
        # scratch as loky killed and replaced "leaking" workers).
        with Manager() as manager:
            build_semaphore = manager.Semaphore(_MAX_CONCURRENT_BUILDS)
            executor = get_reusable_executor(
                max_workers=n_jobs, initializer=_init_worker,
                initargs=(build_semaphore,), reuse=True,
            )
            futures = [
                executor.submit(
                    _process_one_toy, scale, mu_true, tes_true, toy_index, rng_seed,
                    fit_config_path, measurement, scan_param, scan_grid,
                    fit_strategy, freeze_params, statistics_cfg,
                    results_path, fieldnames, bounds,
                )
                for scale, mu_true, tes_true, toy_index, rng_seed in tasks
            ]
            n_done = 0
            for future in as_completed(futures):
                future.result()
                n_done += 1
                if n_done % 100 == 0 or n_done == len(futures):
                    logger.info(f"Completed {n_done}/{len(futures)} toys")

    logger.info("All toys complete. Computing relative MSE vs. sample size.")
    df = pd.read_csv(results_path)
    relmse = compute_relmse(df, statistics_cfg)

    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    relmse_path = os.path.join(os.path.dirname(results_path), "sample_size_relmse.csv")
    relmse.to_csv(relmse_path, index=False)
    logger.info(f"Saved relative MSE table: {relmse_path}")

    os.makedirs(plots_dir, exist_ok=True)
    make_figure(relmse, os.path.join(plots_dir, "relmse_vs_sample_size.pdf"))

    logger.info("Sample-size study completed successfully.")


if __name__ == "__main__":
    main()
