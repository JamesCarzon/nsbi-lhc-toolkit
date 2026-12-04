"""
For a grid of true (mu_htautau, TES) values, throw many toys and construct
confidence intervals -- for every configured named test statistic (LRS and
each FTS variant) x every configured confidence level (e.g. 1sigma,
2sigma) -- using the trained quantile-regression critical values
(histogram model only -- the QR models were calibrated on its test-
statistic distributions, not NSBI's). Save the intervals, then aggregate
average length and coverage proportion per grid point and plot grouped
boxplots (one box per statistic) as a function of mu, one plot per
confidence level.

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
import gc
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
from catboost import CatBoostRegressor
from multiprocessing import Manager

from nsbi_common_utils.quantile_regression import _select_n_jobs
import sys
# Shared modules (toy_study, ...) live one level up, in scripts/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from toy_study import (build_model, load_config, append_result_row, load_statistics_config, insert_suffix,
                       check_toy_fit_consistency, SCAN_BOUNDS, load_scan_bounds)
from train_quantile_regression import _cap_n_jobs_by_memory, _build_statistics

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)


# The scan/QR-training domain is intentionally wider than the physical
# mu_htautau range (extends to negative mu -- see config.pipeline.yaml's
# priors.mu_htautau comment) so the profile scan and FTS's focus-weighted
# integral aren't artificially truncated right at the mu=0 boundary. But a
# reported confidence interval should still be physically meaningful, so
# _construct_ci's lower bound gets floored back to this value.
MU_FLOOR = 0.0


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
    add_bounds_and_cells_args(parser)
    return parser.parse_args()


def add_bounds_and_cells_args(parser):
    """--scan_bounds and --cells, shared with asymptotic/construction_study.py."""
    parser.add_argument(
        "--scan_bounds", nargs="+", default=None, metavar="NAME=LO,HI",
        help="Override the config's scan_bounds per parameter (e.g. TES=-2,2). Outputs get a "
             "suffix naming the overridden bounds (scan_bounds_suffix).",
    )
    parser.add_argument(
        "--cells", nargs="+", default=None, metavar="MU,TES",
        help="Only run these (mu_true, TES_true) grid points (e.g. 0.6,-1 1.5,1). Toy seeds are "
             "still assigned over the full configured grid, so toys stay paired with a full run.",
    )


def scan_bounds_suffix(config_workflow, bounds):
    """Output-path suffix for bounds that differ from the config's (e.g. "_bTES-2to2"); "" otherwise."""
    base = load_scan_bounds(config_workflow)
    return "".join(f"_b{name}{lo:g}to{hi:g}" for name, (lo, hi) in sorted(bounds.items())
                   if base.get(name) != (lo, hi))


def parse_cells(cells):
    """--cells entries "MU,TES" -> set of (mu, tes) floats; None -> None (all grid points)."""
    if cells is None:
        return None
    return {tuple(float(v) for v in cell.split(",")) for cell in cells}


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
# _get_cached_model, but also holds the loaded (multi-alpha) QR models, one
# per named statistic, since a joblib worker process services many
# delayed() calls and should pay the expensive workspace/JIT build +
# model-file load cost once, not once per toy.
_worker_cache = {}


# Bounds how many workers build their model COPY at once, so the initial
# startup wave of n_jobs simultaneous builds doesn't transiently spike
# memory past what n_jobs x ~2GB steady-state alone would need. Cheap
# insurance (~15s/worker, one-time) against a multi-hour run; all n_jobs
# workers still run at full parallelism for the actual (cheap, CPU-bound)
# toy processing once built.
_MAX_CONCURRENT_BUILDS = 1

# The REAL cause of both the extreme slowdown and the original n_jobs=20 OOM
# turned out not to be concurrent-build contention: it's loky's own
# memory-leak-detection heuristic (process_executor._MAX_MEMORY_LEAK_SIZE,
# hardcoded to 300MB) mistaking a worker's intentional, one-time ~2GB model
# build (cached in _worker_cache and held resident on purpose for the rest
# of that worker's life) for a leak. Confirmed empirically: worker PIDs were
# observed climbing continuously throughout a run (LokyProcess-4 up to
# LokyProcess-42 over 23 minutes) and "Opening config file" was logged once
# per TOY rather than once per WORKER -- i.e. every worker was being killed
# and replaced within a few tasks of finishing its build, forcing the
# replacement to rebuild from scratch (losing the cache), which explains
# both the slowdown (constant rebuild churn) and the OOM (many forced
# rebuilds landing simultaneously under memory pressure at high n_jobs).
# joblib.Parallel doesn't expose loky's `initializer` hook, and pre-creating
# the reusable executor ourselves only sticks if joblib's own later call
# would otherwise recreate it with different kwargs -- so we drive the loky
# executor directly here instead of going through Parallel/delayed.
# Worker-global, set once at process startup by _init_worker (loky
# `initializer`/`initargs`) -- NOT passed as a per-task argument. Passing a
# Manager().Semaphore() proxy as an argument to every one of hundreds of
# submitted tasks means every task's unpickling reconstructs a fresh client
# connection to the single-threaded Manager server process; with many
# workers doing this hundreds of times, that IPC overhead dominates actual
# (sub-second) toy compute time and was the real explanation for throughput
# far below what an isolated per-toy timing test showed (~0.4s/toy) --
# worse than the CPU load average (~1/32 cores busy) suggested was possible
# from compute alone. Passed once per worker instead, at spawn time.
_build_semaphore = None


def _init_worker(build_semaphore):
    """Runs once in each freshly spawned worker process (loky `initializer`)."""
    global _build_semaphore
    _build_semaphore = build_semaphore
    import joblib.externals.loky.process_executor as _pe
    _pe._MAX_MEMORY_LEAK_SIZE = int(4 * 1024**3)  # comfortably above the ~2GB model+QR footprint


def _get_cached(fit_config_path, measurement, qr_models_dir, statistic_names):
    key = (fit_config_path, measurement, qr_models_dir, tuple(statistic_names))
    if key not in _worker_cache:
        if _build_semaphore is not None:
            with _build_semaphore:
                model = build_model(fit_config_path, measurement)
        else:
            model = build_model(fit_config_path, measurement)
        qr_models = {}
        for name in statistic_names:
            qr = CatBoostRegressor()
            qr.load_model(os.path.join(qr_models_dir, f"{name}_qr_model.cbm"))
            qr_models[name] = qr
        _worker_cache[key] = {"model": model, "qr_models": qr_models}
    return _worker_cache[key]


def _construct_ci(scan_grid, nll, crit, true_value, floor=None):
    """The accepted region is where the test statistic falls at/below the
    QR-predicted critical value; the CI is [min, max] of the accepted grid
    points (a standard grid-scan CI approximation, resolution-limited by
    scan_size). Empty acceptance -> NaN bounds, zero length, no coverage.

    `floor`, if given, truncates only the reported lower bound (e.g. to
    mu_htautau's physical floor of 0) -- the accepted-region min/max above
    is still computed over the FULL (unclipped) scan_grid/nll passed in, so
    the underlying MIGRAD solutions and (for FTS) the focus-weighted
    integral already ran over the whole configured range; only the
    reported interval gets clipped. If the entire accepted region sits
    below the floor, the truncated interval is empty (treated the same as
    an empty acceptance)."""
    accepted = nll <= crit
    if not np.any(accepted):
        return np.nan, np.nan, 0.0, False
    lo, hi = float(scan_grid[accepted].min()), float(scan_grid[accepted].max())
    if floor is not None:
        lo = max(lo, floor)
        if lo > hi:
            return np.nan, np.nan, 0.0, False
    return lo, hi, hi - lo, bool(lo <= true_value <= hi)


_TOYS_SINCE_GC = 0
_GC_EVERY_N_TOYS = 5


def _process_one_toy(mu_true, tes_true, toy_index, rng_seed,
                      fit_config_path, measurement, scan_param, scan_grid,
                      fit_strategy, freeze_params, statistics_cfg, alpha_levels,
                      qr_models_dir, results_path, fieldnames, bounds=SCAN_BOUNDS):
    """One toy at one grid point: throw it, scan every configured statistic
    in ONE perform_multi_profile_scan call (shares the restricted-MLE fits
    across all of them -- was 2 full MIGRAD-scan passes per toy for LRS/FTS
    alone, now 1 regardless of how many statistics are configured),
    construct one confidence interval per (statistic, alpha level) pair,
    append the result row. Runs inside a joblib worker.

    Forces a gc.collect() every _GC_EVERY_N_TOYS toys (per worker) -- a
    16-worker run was observed to accumulate memory steadily over several
    minutes of toy processing (not just the one-time model build) until the
    host ran out of memory; JAX arrays/XLA buffers holding reference cycles
    that the generational collector doesn't reliably catch on its own is
    the leading suspect, so a periodic forced collection is cheap insurance
    against that growth compounding across a multi-hour run. This does NOT
    touch _worker_cache (the built model/QR models stay resident/cached as
    normal) -- it only reclaims otherwise-unreferenced objects left over
    from prior toys' scans."""
    global _TOYS_SINCE_GC
    statistic_names = list(statistics_cfg)
    cached = _get_cached(fit_config_path, measurement, qr_models_dir, statistic_names)
    model = cached["model"]
    statistics = _build_statistics(statistics_cfg)

    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]]  = mu_true
    true_param_vec[model["idx_tes"]] = tes_true
    check_toy_fit_consistency(model, true_param_vec, freeze_params, bounds)

    rng = np.random.default_rng(rng_seed)
    toy = model["model"].throw_toy(true_param_vec, rng)
    model["model"].set_observed_data(**toy)

    scan_points, stat_values, rmle = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, statistics=statistics, return_rmle=True,
        bounds=bounds)

    row = {"mu_true": mu_true, "tes_true": tes_true, "toy_index": toy_index}
    for name in statistic_names:
        crit = cached["qr_models"][name].predict(np.column_stack([scan_grid, rmle["TES"]]))  # (n_scan, n_alpha)
        for i, lvl in enumerate(alpha_levels):
            lo, hi, length, covered = _construct_ci(scan_points, stat_values[name], crit[:, i], mu_true, floor=MU_FLOOR)
            prefix = f"{name}_{lvl['sigma']}sigma"
            row[f"{prefix}_lower"]   = lo
            row[f"{prefix}_upper"]   = hi
            row[f"{prefix}_length"]  = length
            row[f"{prefix}_covered"] = covered

    append_result_row(results_path, row, fieldnames)

    _TOYS_SINCE_GC += 1
    if _TOYS_SINCE_GC >= _GC_EVERY_N_TOYS:
        _TOYS_SINCE_GC = 0
        gc.collect()


def save_boxplot(summary, mu_values, value_cols, labels, ylabel,
                  plots_dir, output_name, reference_line=None, ylim=None, title=None):
    """Grouped boxplot as a function of mu -- one box per (value_cols[i],
    labels[i]) series at each mu tick, boxing the spread across TES (from
    the per-(mu,tes) summary table)."""
    os.makedirs(plots_dir, exist_ok=True)

    n_series = len(value_cols)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    positions_base = np.arange(len(mu_values)) * (n_series + 1)

    fig, ax = plt.subplots(figsize=(max(14, n_series * len(mu_values) * 0.4), 7))
    legend_handles = []
    for i, (col, label) in enumerate(zip(value_cols, labels)):
        data = [summary.loc[np.isclose(summary["mu_true"], mu), col].values for mu in mu_values]
        positions = positions_base + i
        bp = ax.boxplot(data, positions=positions, widths=0.8, patch_artist=True)
        for box in bp["boxes"]:
            box.set_facecolor(colors[i % len(colors)])
        legend_handles.append(bp["boxes"][0])

    if reference_line is not None:
        ax.axhline(reference_line, color="gray", linestyle=":", linewidth=2)

    if ylim is not None:
        bottom, top = ylim
        ax.set_ylim(bottom=bottom if bottom is not None else ax.get_ylim()[0],
                    top=top if top is not None else ax.get_ylim()[1])

    ax.set_xticks(positions_base + (n_series - 1) / 2)
    ax.set_xticklabels([f"{mu:.1f}" for mu in mu_values])
    ax.set_xlabel(r"$\mu_{h\tau\tau}$ (true)", fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.legend(legend_handles, labels, fontsize=10, frameon=False, ncol=min(n_series, 5))

    hep.atlas.label(data=False, label="Internal", loc=0, ax=ax)
    if title is not None:
        ax.set_title(title, fontsize=14, pad=14)
    fig.tight_layout()

    out_path = os.path.join(plots_dir, output_name)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")


def summarize_and_plot(results_path, summary_path, paired_summary_path, plots_dir,
                       statistic_names, alpha_levels, mu_grid, scan_grid):
    """Aggregate a construction-results CSV into the per-(mu, TES) summary and paired
    FTS/LRS length-ratio summary CSVs, and draw the length/coverage boxplots. Shared with
    asymptotic/construction_study.py, which writes a CSV with identical columns."""
    df = pd.read_csv(results_path)
    for name in statistic_names:
        for lvl in alpha_levels:
            prefix = f"{name}_{lvl['sigma']}sigma"
            df[f"{prefix}_upper_below"] = df[f"{prefix}_upper"] < df["mu_true"]
            df[f"{prefix}_lower_above"] = df[f"{prefix}_lower"] > df["mu_true"]
    agg_kwargs = {}
    for name in statistic_names:
        for lvl in alpha_levels:
            prefix = f"{name}_{lvl['sigma']}sigma"
            agg_kwargs[f"{prefix}_avg_length"] = (f"{prefix}_length", "mean")
            agg_kwargs[f"{prefix}_length_q25"] = (f"{prefix}_length", lambda x: x.quantile(0.25))
            agg_kwargs[f"{prefix}_length_q50"] = (f"{prefix}_length", "median")
            agg_kwargs[f"{prefix}_length_q75"] = (f"{prefix}_length", lambda x: x.quantile(0.75))
            agg_kwargs[f"{prefix}_coverage"]   = (f"{prefix}_covered", "mean")
            # Misses split by side: a shift of mu_hat moves misses from one side to the other while
            # leaving a symmetric (LRS) interval's total coverage nearly unchanged.
            agg_kwargs[f"{prefix}_miss_below"] = (f"{prefix}_upper_below", "mean")
            agg_kwargs[f"{prefix}_miss_above"] = (f"{prefix}_lower_above", "mean")
            # Fraction of toys where no scan point was accepted anywhere (the
            # test statistic never dipped below its QR-predicted critical
            # value) -- _construct_ci reports these as NaN lower/upper bounds,
            # zero length, not covered. Much more common for FTS than LRS
            # (LRS is always min-subtracted per toy, guaranteeing at least one
            # accepted point at its own minimum; FTS's toy-specific
            # focus-weighted denominator has no such guarantee).
            agg_kwargs[f"{prefix}_nan_rate"] = (f"{prefix}_lower", lambda x: x.isna().mean())
    summary = df.groupby(["mu_true", "tes_true"]).agg(n_toys=("toy_index", "count"), **agg_kwargs).reset_index()
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}")

    # Paired per-toy length ratio FTS / LRS (both evaluated on the same toy),
    # summarized by quartiles across toys. The LRS denominator is floored at
    # the scan-grid spacing -- its resolution -- so empty or single-point LRS
    # intervals (length 0) don't blow up the ratio.
    fts_names = [name for name in statistic_names if name != "LRS"]
    keys = ["mu_true", "tes_true"]
    grid_step = scan_grid[1] - scan_grid[0]
    ratio_cols = {}
    for lvl in alpha_levels:
        sigma = lvl["sigma"]
        lrs_length = df[f"LRS_{sigma}sigma_length"].clip(lower=grid_step)
        for fts_name in fts_names:
            ratio_cols[f"{fts_name}_{sigma}sigma_ratio"] = df[f"{fts_name}_{sigma}sigma_length"] / lrs_length
    ratios = pd.concat([df[keys], pd.DataFrame(ratio_cols)], axis=1)
    quartiles = ratios.groupby(keys).quantile([0.25, 0.5, 0.75]).unstack()
    quartiles.columns = [f"{col}_q{int(round(p * 100))}" for col, p in quartiles.columns]
    paired = summary[keys + ["n_toys"]].merge(quartiles.reset_index(), on=keys)
    paired.to_csv(paired_summary_path, index=False)
    logger.info(f"Saved paired summary: {paired_summary_path}")

    mu_grid = [mu for mu in mu_grid if np.isclose(summary["mu_true"], mu).any()]  # e.g. a --cells run
    plot_construction_boxplots(summary, statistic_names, alpha_levels, mu_grid, plots_dir)


def plot_construction_boxplots(summary, statistic_names, alpha_levels, mu_grid, plots_dir,
                               title=None, paired_dir=None):
    """Coverage and average-length boxplots from a construction summary (one figure per level with
    every statistic, then one LRS-vs-FTS pair per FTS statistic, in paired_dir, default plots_dir),
    each optionally titled."""
    paired_dir = paired_dir or plots_dir
    fts_names = [name for name in statistic_names if name != "LRS"]
    logger.info("Generating boxplots (one length + one coverage plot per confidence level).")
    for lvl in alpha_levels:
        sigma = lvl["sigma"]
        length_cols   = [f"{name}_{sigma}sigma_avg_length" for name in statistic_names]
        coverage_cols = [f"{name}_{sigma}sigma_coverage" for name in statistic_names]
        save_boxplot(
            summary, mu_grid, length_cols, statistic_names,
            ylabel=f"Average CI length ({sigma}$\\sigma$)", plots_dir=plots_dir,
            output_name=f"length_boxplot_{sigma}sigma.png", ylim=(0, None), title=title,
        )
        save_boxplot(
            summary, mu_grid, coverage_cols, statistic_names,
            ylabel=f"Coverage proportion ({sigma}$\\sigma$)", plots_dir=plots_dir,
            output_name=f"coverage_boxplot_{sigma}sigma.png",
            reference_line=lvl["alpha"], ylim=(0, 1), title=title,
        )

    logger.info("Generating paired LRS-vs-each-FTS-variant boxplots.")
    for lvl in alpha_levels:
        sigma = lvl["sigma"]
        for fts_name in fts_names:
            save_boxplot(
                summary, mu_grid,
                [f"LRS_{sigma}sigma_avg_length", f"{fts_name}_{sigma}sigma_avg_length"],
                ["LRS", fts_name],
                ylabel=f"Average CI length ({sigma}$\\sigma$)", plots_dir=paired_dir,
                output_name=f"length_boxplot_{sigma}sigma_LRS_vs_{fts_name}.png", ylim=(0, None), title=title,
            )
            save_boxplot(
                summary, mu_grid,
                [f"LRS_{sigma}sigma_coverage", f"{fts_name}_{sigma}sigma_coverage"],
                ["LRS", fts_name],
                ylabel=f"Coverage proportion ({sigma}$\\sigma$)", plots_dir=paired_dir,
                output_name=f"coverage_boxplot_{sigma}sigma_LRS_vs_{fts_name}.png",
                reference_line=lvl["alpha"], ylim=(0, 1), title=title,
            )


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
    statistics_cfg = load_statistics_config(ts_config)
    statistic_names = list(statistics_cfg)

    alpha_levels  = load_config(args.config)["train_quantile_regression"]["quantile_regression"]["alpha_levels"]
    qr_models_dir = config_workflow["qr_models_dir"]

    bounds = load_scan_bounds(config_workflow, args.scan_bounds)
    suffix = scan_bounds_suffix(config_workflow, bounds)
    cells  = parse_cells(args.cells)
    logger.info(f"Profile bounds: {bounds}" + (f" (outputs suffixed {suffix})" if suffix else ""))

    results_path = insert_suffix(config_workflow["output"]["results_path"], suffix)
    summary_path = insert_suffix(config_workflow["output"]["summary_path"], suffix)
    plots_dir    = insert_suffix(config_workflow["output"]["plots_dir"], suffix)

    n_jobs_config = args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2)
    if args.n_jobs is not None:
        # Explicit --n_jobs: trust the user's judgment and skip the memory
        # safety cap -- that cap is tuned around a generic conservative
        # per-worker estimate and can be far too cautious on a host where
        # the real footprint is known (e.g. from watching `free -h`) to be
        # much lower. Only the config-derived default gets auto-capped.
        n_jobs = _select_n_jobs(n_jobs_config)
        logger.info(f"Resolved n_jobs={n_jobs} (explicit --n_jobs={n_jobs_config}, memory cap skipped)")
    else:
        n_jobs = _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config))
        logger.info(f"Resolved n_jobs={n_jobs} (from config value {n_jobs_config}, memory-capped)")

    grid_points = [(mu, tes) for mu in mu_grid for tes in tes_grid]
    n_total     = len(grid_points) * n_toys
    child_seeds = np.random.SeedSequence(seed).spawn(n_total)

    completed = load_completed(results_path)
    fieldnames = ["mu_true", "tes_true", "toy_index"]
    for name in statistic_names:
        for lvl in alpha_levels:
            prefix = f"{name}_{lvl['sigma']}sigma"
            fieldnames += [f"{prefix}_lower", f"{prefix}_upper", f"{prefix}_length", f"{prefix}_covered"]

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
            if cells is not None and (mu_true, tes_true) not in cells:
                continue
            tasks.append((mu_true, tes_true, toy_index, rng_seed))

    logger.info(f"{len(tasks)}/{n_total} toys to process")

    if tasks:
        # Shared across all worker processes (not just this one) via a
        # Manager proxy -- bounds how many build their model copy at once,
        # independent of n_jobs itself (see _MAX_CONCURRENT_BUILDS). Passed
        # once per worker via initargs (see _init_worker), NOT as a per-task
        # argument -- see _build_semaphore's docstring for why that matters.
        with Manager() as manager:
            build_semaphore = manager.Semaphore(_MAX_CONCURRENT_BUILDS)
            executor = get_reusable_executor(
                max_workers=n_jobs, initializer=_init_worker,
                initargs=(build_semaphore,), reuse=True,
            )
            futures = [
                executor.submit(
                    _process_one_toy, mu_true, tes_true, toy_index, rng_seed,
                    fit_config_path, measurement, scan_param, scan_grid,
                    fit_strategy, freeze_params, statistics_cfg, alpha_levels,
                    qr_models_dir, results_path, fieldnames, bounds,
                )
                for mu_true, tes_true, toy_index, rng_seed in tasks
            ]
            n_done = 0
            for future in as_completed(futures):
                future.result()  # re-raise any worker exception
                n_done += 1
                if n_done % 10 == 0 or n_done == len(futures):
                    logger.info(f"Completed {n_done}/{len(futures)} toys")

    logger.info("All toys complete. Aggregating summary statistics.")
    paired_summary_path = insert_suffix(config_workflow["output"].get(
        "paired_summary_path",
        os.path.join(os.path.dirname(config_workflow["output"]["summary_path"]), "paired_construction_summary.csv"),
    ), suffix)
    summarize_and_plot(results_path, summary_path, paired_summary_path, plots_dir,
                       statistic_names, alpha_levels, mu_grid, scan_grid)

    logger.info("Construction study workflow completed successfully.")


if __name__ == "__main__":
    main()
