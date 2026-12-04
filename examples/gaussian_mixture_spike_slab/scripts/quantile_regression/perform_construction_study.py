"""Direct adaptation of
FAIR_universe_Higgs_tautau/scripts/perform_construction_study.py: for a grid
of true (mu, nu) values, throws many toys and constructs confidence
intervals -- for every configured named test statistic (LRS, FTS_narrow,
FTS_wide) x every configured confidence level -- using the trained
quantile-regression critical values (histogram model only). Saves the
intervals, then aggregates average length and coverage proportion per grid
point and plots grouped boxplots as a function of mu, one plot per
confidence level. All scaffolding (resumable CSV, joblib + loky executor
with per-worker model/QR caching, build-serialization semaphore,
_construct_ci) is unchanged from the Higgs version -- only parameter names
and SCAN_BOUNDS/MU_FLOOR differ.
"""

import os
import sys

# See train_quantile_regression.py's identical comment: forcing CPU only
# makes sense for the histogram model; NSBI's larger per-call compute
# benefits from GPU. Scanned from argv directly since this must run before
# `import jax`.
_is_nsbi_run = "--model" in sys.argv and "nsbi" in sys.argv[sys.argv.index("--model"):sys.argv.index("--model") + 2]
if not _is_nsbi_run:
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
import math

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
# Shared modules (toy_study, ...) live one level up, in scripts/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from toy_study import build_model, load_config, append_result_row, load_statistics_config, yield_scale_path
from train_quantile_regression import _cap_n_jobs_by_memory, _build_statistics

import gmm_analytic

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)

# Restricted-MLE nu_pull (the actual fit parameter, NOT physical nu -- see
# config_fit_nsbi.yml's Systematics comment / KNOWN_ISSUES.md) is kept inside
# gmm_analytic.NU_FIT_RANGE. That is wider than the QR models' training domain
# (priors.nu), so QR evaluated at nu_hat outside it extrapolates (CatBoost: flat).
# Applied to BOTH models (unlike NSBI_BOUNDS below, which adds an mu bound
# and is NSBI-only) -- this predates and is independent of the NSBI-specific
# Migrad-blowup fix in KNOWN_ISSUES.md.
SCAN_BOUNDS = {"nu_pull": tuple(gmm_analytic.pull_from_nu(nu) for nu in gmm_analytic.NU_FIT_RANGE)}

# Applied ONLY when --model nsbi -- adds the mu bound on top of SCAN_BOUNDS.
# See KNOWN_ISSUES.md's Migrad-blowup entry (bounds needed for fit stability)
# and this variant's boundary-coverage entry (why the lower bound is now
# -1.0, not the physical 0.0 -- unlike the parent gaussian_mixture example,
# this design's matched-mean spike-and-slab covariance-only difference keeps
# the per-event intensity dnu/dx(x) non-negative down to mu~=-4.6 (R_max
# closed-form check in gmm_analytic.py), so extending the FIT domain to
# mu=-1 to smooth the boundary-driven coverage distortion is safe here,
# unlike the parent example where it wasn't).
# NSBI keeps the original nu range (its nu ratio networks are trained on it; Migrad stability).
NSBI_BOUNDS = {"nu_pull": (gmm_analytic.pull_from_nu(-0.5), gmm_analytic.pull_from_nu(0.5)), "mu": (-1.0, 5.0)}

# mu's scan/QR-training domain is extended below its physical floor
# (mirroring Higgs's mu_htautau) specifically to smooth the boundary-driven
# coverage distortion (Self-Liang/Chernoff mixture phenomenon for a
# parameter pinned at a hard boundary) -- see KNOWN_ISSUES.md. _construct_ci
# floors REPORTED intervals back to the physical range so this extension
# never changes what's reported, only the fit/calibration domain.
MU_FLOOR = 0.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Construction/coverage study: throw toys at a grid of true "
                     "(mu, nu) points, build LRS/FTS confidence intervals "
                     "from the trained QR critical values, and check coverage + "
                     "interval length away from the calibration point."
    )
    parser.add_argument(
        "--config", type=str, default="config.pipeline.yaml",
        help="Path to the main pipeline configuration file.",
    )
    parser.add_argument(
        "--model", type=str, default="hist", choices=["hist", "nsbi"],
        help="Which fit config to run against: 'hist' (default, config's "
             "histogram_fit_config) or 'nsbi' (config's nsbi_fit_config). NSBI runs "
             "get NSBI_BOUNDS applied (mu + nu_pull) -- see KNOWN_ISSUES.md.",
    )
    parser.add_argument(
        "--n_toys", type=int, default=None,
        help="Override the config's n_toys (e.g. for a quick smoke test, or a "
             "per-shard toy count when sharding across machines -- see --seed/"
             "--results_path and scripts/merge_qr_shards.py's sibling pattern; "
             "there's no dedicated merge_construction_shards.py, just concatenate "
             "shard CSVs with pandas, no sample_index-style reassignment needed "
             "since toy_index is only used for within-run resumability).",
    )
    parser.add_argument(
        "--n_jobs", type=int, default=None,
        help="Override the config's n_jobs.",
    )
    parser.add_argument(
        "--yield_scale", type=float, default=1.0,
        help="Multiply every histogram yield by this factor (sample size 1050 * yield_scale; see "
             "workspace_builder.scale_workspace). Loads the QR models trained at the same yield scale "
             "(train_quantile_regression.py --yield_scale) and suffixes outputs with '_x{yield_scale}'. "
             "Histogram model only.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override the config's seed. Combined with --results_path, lets "
             "independent machines each throw their own IID toy batch for "
             "sharded data generation without racing on the same output file "
             "or duplicating the same draws (mirrors train_quantile_regression.py).",
    )
    parser.add_argument(
        "--results_path", type=str, default=None,
        help="Override the config's output.results_path (e.g. a per-shard "
             "results CSV when sharding across machines).",
    )
    return parser.parse_args()


def load_completed(results_path):
    """Return the set of (mu_true, nu_true, toy_index) rows already present
    in results_path, so a restarted/supplemented run can skip them."""
    completed = set()
    if os.path.exists(results_path):
        with open(results_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed.add((
                    float(row["mu_true"]), float(row["nu_true"]), int(row["toy_index"]),
                ))
    return completed


_worker_cache = {}
_MAX_CONCURRENT_BUILDS = 1

# Worker-global, set once per worker at spawn time by _init_worker (loky initializer/initargs), NOT
# passed as a per-task argument: a Manager().Semaphore() proxy in every task's arguments makes each
# task reconnect to the single-threaded Manager server, and that IPC overhead dominated the actual
# toy compute (workers observed at ~15% CPU each). Same fix as
# FAIR_universe_Higgs_tautau/scripts/perform_construction_study.py -- see the comment there.
_build_semaphore = None

# Forced gc.collect() every few toys per worker, as in the FAIR version: worker memory was observed to
# creep over long runs (JAX/XLA buffers in reference cycles), and the ~1-2 GB/worker footprint leaves
# little headroom on 62 GB hosts.
_TOYS_SINCE_GC = 0
_GC_EVERY_N_TOYS = 5


def _init_worker(build_semaphore):
    """Runs once in each freshly spawned worker process (loky `initializer`)."""
    global _build_semaphore
    _build_semaphore = build_semaphore
    import joblib.externals.loky.process_executor as _pe
    _pe._MAX_MEMORY_LEAK_SIZE = int(4 * 1024**3)


def _get_cached(fit_config_path, measurement, qr_models_dir, statistic_names, alpha_levels, yield_scale=1.0):
    key = (fit_config_path, measurement, qr_models_dir, tuple(statistic_names), yield_scale)
    if key not in _worker_cache:
        if _build_semaphore is not None:
            with _build_semaphore:
                model = build_model(fit_config_path, measurement, yield_scale)
        else:
            model = build_model(fit_config_path, measurement, yield_scale)
        # One independent single-quantile CatBoost model per (statistic,
        # alpha level) -- see train_quantile_regression.py's _train_one_qr
        # docstring / KNOWN_ISSUES.md for why.
        qr_models = {}
        for name in statistic_names:
            for lvl in alpha_levels:
                qr = CatBoostRegressor()
                qr.load_model(os.path.join(qr_models_dir, f"{name}_{lvl['sigma']}sigma_qr_model.cbm"))
                qr_models[(name, lvl['sigma'])] = qr
        _worker_cache[key] = {"model": model, "qr_models": qr_models}
    return _worker_cache[key]


def _construct_ci(scan_grid, nll, crit, true_value, floor=None):
    """The accepted region is where the test statistic falls at/below the
    QR-predicted critical value; the CI is [min, max] of the accepted grid
    points. Empty acceptance -> NaN bounds, zero length, no coverage."""
    accepted = nll <= crit
    if not np.any(accepted):
        return np.nan, np.nan, 0.0, False
    lo, hi = float(scan_grid[accepted].min()), float(scan_grid[accepted].max())
    if floor is not None:
        lo = max(lo, floor)
        if lo > hi:
            return np.nan, np.nan, 0.0, False
    return lo, hi, hi - lo, bool(lo <= true_value <= hi)


def _process_one_toy(mu_true, nu_true, toy_index, rng_seed,
                      fit_config_path, measurement, scan_param, scan_grid,
                      fit_strategy, freeze_params, statistics_cfg, alpha_levels,
                      qr_models_dir, results_path, fieldnames,
                      bounds=SCAN_BOUNDS, yield_scale=1.0):
    """One toy at one grid point: throw it, scan every configured statistic
    in ONE perform_multi_profile_scan call, construct one confidence
    interval per (statistic, alpha level) pair, append the result row."""
    global _TOYS_SINCE_GC
    statistic_names = list(statistics_cfg)
    cached = _get_cached(fit_config_path, measurement, qr_models_dir, statistic_names, alpha_levels, yield_scale)
    model = cached["model"]
    statistics = _build_statistics(statistics_cfg)

    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]] = mu_true
    true_param_vec[model["idx_nu"]] = gmm_analytic.pull_from_nu(nu_true)

    rng = np.random.default_rng(rng_seed)
    toy = model["model"].throw_toy(true_param_vec, rng)
    model["model"].set_observed_data(**toy)

    scan_points, stat_values, rmle = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, statistics=statistics, return_rmle=True,
        bounds=bounds)

    # rmle["nu_pull"] is the profiled fit parameter -- convert to physical nu
    # before feeding the QR model, since it was trained on physical nu_true.
    rmle_nu_physical = gmm_analytic.nu_from_pull(rmle["nu_pull"])

    row = {"mu_true": mu_true, "nu_true": nu_true, "toy_index": toy_index}
    for name in statistic_names:
        for lvl in alpha_levels:
            crit = cached["qr_models"][(name, lvl['sigma'])].predict(np.column_stack([scan_grid, rmle_nu_physical]))  # (n_scan,)
            lo, hi, length, covered = _construct_ci(scan_points, stat_values[name], crit, mu_true, floor=MU_FLOOR)
            prefix = f"{name}_{lvl['sigma']}sigma"
            row[f"{prefix}_lower"] = lo
            row[f"{prefix}_upper"] = hi
            row[f"{prefix}_length"] = length
            row[f"{prefix}_covered"] = covered

    append_result_row(results_path, row, fieldnames)

    _TOYS_SINCE_GC += 1
    if _TOYS_SINCE_GC >= _GC_EVERY_N_TOYS:
        _TOYS_SINCE_GC = 0
        gc.collect()


def save_boxplot(summary, mu_values, value_cols, labels, ylabel,
                  plots_dir, output_name, reference_line=None, ylim=None, title=None):
    """Grouped boxplot as a function of mu -- one box per (value_cols[i],
    labels[i]) series at each mu tick, boxing the spread across nu (from the
    per-(mu,nu) summary table)."""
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
    ax.set_xlabel(r"$\mu$ (true)", fontsize=18)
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
    """Aggregate a construction-results CSV into the per-(mu, nu) summary and paired
    FTS/LRS length-ratio summary CSVs, and draw the length/coverage boxplots. Shared with
    asymptotic/construction_study.py, which writes a CSV with identical columns."""
    df = pd.read_csv(results_path)
    agg_kwargs = {}
    for name in statistic_names:
        for lvl in alpha_levels:
            prefix = f"{name}_{lvl['sigma']}sigma"
            agg_kwargs[f"{prefix}_avg_length"] = (f"{prefix}_length", "mean")
            agg_kwargs[f"{prefix}_length_q25"] = (f"{prefix}_length", lambda x: x.quantile(0.25))
            agg_kwargs[f"{prefix}_length_q50"] = (f"{prefix}_length", "median")
            agg_kwargs[f"{prefix}_length_q75"] = (f"{prefix}_length", lambda x: x.quantile(0.75))
            agg_kwargs[f"{prefix}_coverage"] = (f"{prefix}_covered", "mean")
            agg_kwargs[f"{prefix}_nan_rate"] = (f"{prefix}_lower", lambda x: x.isna().mean())
    summary = df.groupby(["mu_true", "nu_true"]).agg(n_toys=("toy_index", "count"), **agg_kwargs).reset_index()
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}")

    # Paired per-toy length ratio FTS / LRS (both evaluated on the same toy),
    # summarized by quartiles across toys. The LRS denominator is floored at
    # the scan-grid spacing -- its resolution -- so empty or single-point LRS
    # intervals (length 0) don't blow up the ratio.
    fts_names = [name for name in statistic_names if name != "LRS"]
    keys = ["mu_true", "nu_true"]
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
        length_cols = [f"{name}_{sigma}sigma_avg_length" for name in statistic_names]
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

    seed = args.seed if args.seed is not None else config_workflow["seed"]
    n_toys = args.n_toys if args.n_toys is not None else config_workflow["n_toys"]
    fit_strategy = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    mu_grid = config_workflow["grid"]["mu"]
    nu_grid = config_workflow["grid"]["nu"]
    measurement = config_workflow["measurement"]
    if args.model == "nsbi":
        fit_config_path = config_workflow["nsbi_fit_config"]
        bounds = NSBI_BOUNDS
        logger.info(f"--model nsbi: using {fit_config_path}, NSBI_BOUNDS applied.")
    else:
        fit_config_path = config_workflow["histogram_fit_config"]
        bounds = SCAN_BOUNDS

    ts_config = config_workflow["test_statistics"]
    scan_param = ts_config["scan_parameter"]
    scan_range = tuple(ts_config["scan_range"])
    scan_size = ts_config["scan_size"]
    scan_grid = np.linspace(scan_range[0], scan_range[1], scan_size)
    statistics_cfg = load_statistics_config(ts_config)
    statistic_names = list(statistics_cfg)

    alpha_levels = load_config(args.config)["train_quantile_regression"]["quantile_regression"]["alpha_levels"]

    if args.yield_scale != 1 and args.model == "nsbi":
        raise ValueError("--yield_scale is only supported for the histogram model")
    if args.yield_scale != 1:
        logger.info(f"Histogram yields scaled by {args.yield_scale:g} (sample size {1050 * args.yield_scale:g})")

    def _suffix_nsbi(path):
        """Mirrors train_quantile_regression.py's output naming (the '_nsbi' suffix, then the
        '_x{yield_scale}' one) -- must find the matching QR models (trained at the same model and
        yield scale) and never overwrite another run's outputs."""
        if args.model == "nsbi":
            root, ext = os.path.splitext(path.rstrip("/"))
            path = f"{root}_nsbi{ext}" if ext else f"{path.rstrip('/')}_nsbi/"
        return yield_scale_path(path, args.yield_scale)

    qr_models_dir = _suffix_nsbi(config_workflow["qr_models_dir"])

    results_path = args.results_path if args.results_path is not None else _suffix_nsbi(config_workflow["output"]["results_path"])
    summary_path = _suffix_nsbi(config_workflow["output"]["summary_path"])
    plots_dir = _suffix_nsbi(config_workflow["output"]["plots_dir"])

    n_jobs_config = args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2)
    if args.n_jobs is not None:
        n_jobs = _select_n_jobs(n_jobs_config)
        logger.info(f"Resolved n_jobs={n_jobs} (explicit --n_jobs={n_jobs_config}, memory cap skipped)")
    else:
        n_jobs = _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config))
        logger.info(f"Resolved n_jobs={n_jobs} (from config value {n_jobs_config}, memory-capped)")

    grid_points = [(mu, nu) for mu in mu_grid for nu in nu_grid]
    n_total = len(grid_points) * n_toys
    child_seeds = np.random.SeedSequence(seed).spawn(n_total)

    completed = load_completed(results_path)
    fieldnames = ["mu_true", "nu_true", "toy_index"]
    for name in statistic_names:
        for lvl in alpha_levels:
            prefix = f"{name}_{lvl['sigma']}sigma"
            fieldnames += [f"{prefix}_lower", f"{prefix}_upper", f"{prefix}_length", f"{prefix}_covered"]

    logger.info(f"Grid: {len(grid_points)} points x {n_toys} toys = {n_total} total toys")
    if completed:
        logger.info(f"Resuming: {len(completed)} (grid point, toy) results already recorded, will be skipped")

    tasks = []
    flat_counter = 0
    for mu_true, nu_true in grid_points:
        for toy_index in range(n_toys):
            rng_seed = child_seeds[flat_counter]
            flat_counter += 1
            if (mu_true, nu_true, toy_index) in completed:
                continue
            tasks.append((mu_true, nu_true, toy_index, rng_seed))

    logger.info(f"{len(tasks)}/{n_total} toys to process")

    if tasks:
        with Manager() as manager:
            build_semaphore = manager.Semaphore(_MAX_CONCURRENT_BUILDS)
            executor = get_reusable_executor(
                max_workers=n_jobs, initializer=_init_worker, initargs=(build_semaphore,), reuse=True,
            )
            futures = [
                executor.submit(
                    _process_one_toy, mu_true, nu_true, toy_index, rng_seed,
                    fit_config_path, measurement, scan_param, scan_grid,
                    fit_strategy, freeze_params, statistics_cfg, alpha_levels,
                    qr_models_dir, results_path, fieldnames,
                    bounds, args.yield_scale,
                )
                for mu_true, nu_true, toy_index, rng_seed in tasks
            ]
            n_done = 0
            for future in as_completed(futures):
                future.result()
                n_done += 1
                if n_done % 10 == 0 or n_done == len(futures):
                    logger.info(f"Completed {n_done}/{len(futures)} toys")

    logger.info("All toys complete. Aggregating summary statistics.")
    paired_summary_path = _suffix_nsbi(config_workflow["output"].get(
        "paired_summary_path",
        os.path.join(os.path.dirname(config_workflow["output"]["summary_path"]), "paired_construction_summary.csv"),
    ))
    summarize_and_plot(results_path, summary_path, paired_summary_path, plots_dir,
                       statistic_names, alpha_levels, mu_grid, scan_grid)

    logger.info("Construction study workflow completed successfully.")


if __name__ == "__main__":
    main()
