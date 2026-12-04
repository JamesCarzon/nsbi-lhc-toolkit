"""Direct adaptation of
FAIR_universe_Higgs_tautau/scripts/train_quantile_regression.py: draws
(mu, nu) from a uniform prior, throws one toy per draw, evaluates LRS/FTS at
each toy's own true (null-hypothesis) point, and trains a quantile regressor
for each statistic's critical value as a function of (mu, nu). All
scaffolding (resumable CSV, joblib parallelism + per-worker model caching,
memory-capped n_jobs) is unchanged from the Higgs version -- only parameter
names and the statistics list (LRS/FTS_narrow/FTS_wide from model.tex,
instead of a sigma/df grid sweep) differ. Sharding across machines
(--results_path/--seed + merge_qr_shards.py) is left in place but unused for
now (single-machine run, per user).
"""

import os
import sys

# Same reasoning as the Higgs version: force CPU (dispatch overhead
# dominates the HISTOGRAM model's tiny per-call compute) and confine each
# joblib worker to single-threaded math. Must be set before `import jax`.
# Does NOT hold for the NSBI model -- its per-call compute (unbinned
# per-event ratio arrays) is large enough that GPU dispatch overhead is
# worth it; forcing CPU there measured ~5x slower (13s/sample vs ~2.5s).
# argv is scanned directly (before argparse runs) since this must execute
# before `import jax`.
_is_nsbi_run = "--model" in sys.argv and "nsbi" in sys.argv[sys.argv.index("--model"):sys.argv.index("--model") + 2]
if not _is_nsbi_run:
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
import psutil
import yaml
import jax
import matplotlib.pyplot as plt
import mplhep as hep
from joblib import Parallel, delayed
from catboost import CatBoostRegressor

import nsbi_common_utils
from nsbi_common_utils.trunct import trunct
from nsbi_common_utils.quantile_regression import train_qr_algorithm, _select_n_jobs
# Shared modules (toy_study, ...) live one level up, in scripts/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from toy_study import build_model, load_statistics_config, yield_scale_path

import gmm_analytic
import math as _math

hep.style.use(hep.style.ATLAS)

# Applied ONLY when --model nsbi -- never to the histogram model. See
# KNOWN_ISSUES.md's Migrad-blowup entry: an unbounded NSBI fit can wander at
# boundary (mu, nu) values, so its restricted-MLE scans need a wall. mu's
# lower bound is -1.0, not the physical 0.0, matching this variant's
# priors.mu below and perform_construction_study.py's NSBI_BOUNDS -- see
# that file's comment for why extending below the physical floor is safe
# here (spike-and-slab's bounded density ratio) where it wasn't for the
# parent gaussian_mixture example.
NSBI_BOUNDS = {
    "mu": (-1.0, 5.0),
    "nu_pull": (gmm_analytic.pull_from_nu(-0.5), gmm_analytic.pull_from_nu(0.5)),
}

# Applied to the histogram model too -- keeps nu_pull inside
# gmm_analytic.NU_FIT_RANGE (wider than the priors' nu range), matching perform_construction_study.py's SCAN_BOUNDS and
# toy_study.py's identical constant. Previously left unbounded here while
# perform_construction_study.py bounded the same parameter when evaluating
# coverage against these QR models -- a train/test Migrad-conditions
# mismatch between building the QR calibration pool and using it.
SCAN_BOUNDS = {"nu_pull": tuple(gmm_analytic.pull_from_nu(nu) for nu in gmm_analytic.NU_FIT_RANGE)}

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Draw (mu, nu) from a uniform prior, throw one toy per draw, "
                     "evaluate LRS/FTS at each toy's own true (null-hypothesis) point, "
                     "and train a quantile regressor for each statistic's critical "
                     "value as a function of (mu, nu). Parallelized across CPU cores "
                     "via joblib (process-based)."
    )
    parser.add_argument(
        "--config", type=str, default="config.pipeline.yaml",
        help="Path to the main pipeline configuration file.",
    )
    parser.add_argument(
        "--model", type=str, default="hist", choices=["hist", "nsbi"],
        help="Which fit config to calibrate against: 'hist' (default, config's "
             "histogram_fit_config) or 'nsbi' (config's nsbi_fit_config). NSBI runs "
             "get NSBI_BOUNDS applied (mu + nu_pull) -- see KNOWN_ISSUES.md.",
    )
    parser.add_argument(
        "--n_samples", type=int, default=None,
        help="Override the config's n_samples (e.g. for a quick smoke test).",
    )
    parser.add_argument(
        "--n_jobs", type=int, default=None,
        help="Override the config's n_jobs (joblib convention: -1 = all cores, "
             "-2 = all but one, etc.).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override the config's seed. Combined with --results_path, lets "
             "independent machines each draw their own IID sample batch for "
             "sharded data generation (see --samples_only) without racing on "
             "the same output file or duplicating the same draws.",
    )
    parser.add_argument(
        "--results_path", type=str, default=None,
        help="Override the config's output.results_path (e.g. a per-shard "
             "samples CSV when sharding data generation across machines).",
    )
    parser.add_argument(
        "--yield_scale", type=float, default=1.0,
        help="Multiply every histogram yield by this factor (sample size 1050 * yield_scale; see "
             "workspace_builder.scale_workspace). Outputs (samples CSV, QR models, plots) get an "
             "'_x{yield_scale}' suffix when it isn't 1. Histogram model only.",
    )
    parser.add_argument(
        "--samples_only", action="store_true",
        help="Only run the toy-throwing/test-statistic data-generation phase "
             "and exit -- skip QR training and example-plot generation.",
    )
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_completed_samples(results_path):
    """Return the set of sample_index values already present in results_path,
    so a restarted run can skip re-drawing/re-evaluating them."""
    completed = set()
    if os.path.exists(results_path):
        with open(results_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed.add(int(row["sample_index"]))
    return completed


def append_result_row(results_path, row, fieldnames):
    """Append one row to results_path, creating it (with header) if needed."""
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    if not os.path.exists(results_path):
        try:
            with open(results_path, "x", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        except FileExistsError:
            pass
    with open(results_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


# Module-level, per-process cache -- see the Higgs version's docstring for
# why models can't be shared across joblib worker processes.
_worker_model_cache = {}


def _get_cached_model(fit_config_path, measurement, yield_scale=1.0):
    key = (fit_config_path, measurement, yield_scale)
    if key not in _worker_model_cache:
        _worker_model_cache[key] = build_model(fit_config_path, measurement, yield_scale)
    return _worker_model_cache[key]


# Measured directly with `/usr/bin/time -v` on a single, isolated
# build_model(histogram_fit_config) call: ~1.19GB peak RSS (1218700 KB) --
# far below Higgs's ~2GB estimate this constant was inherited from (this
# model has only 2 basis samples and no ROOT-ntuple physics-feature I/O).
# 2GB adds a comfortable margin over the measured figure for a worker's
# transient build cost; lower _MEM_SAFETY_FRACTION or raise this if a run
# still OOMs on your machine.
_EST_MEM_PER_WORKER_BYTES = 2.0 * 1024**3
_MEM_SAFETY_FRACTION = 0.6


def _cap_n_jobs_by_memory(n_jobs, mem_per_worker_bytes=_EST_MEM_PER_WORKER_BYTES,
                           safety_fraction=_MEM_SAFETY_FRACTION):
    """Cap n_jobs so that n_jobs * mem_per_worker_bytes doesn't exceed a safe
    fraction of currently available RAM."""
    available = psutil.virtual_memory().available
    budget = available * safety_fraction
    max_workers_by_mem = max(1, int(budget // mem_per_worker_bytes))
    if n_jobs > max_workers_by_mem:
        logger.warning(
            f"Requested n_jobs={n_jobs} would need ~{n_jobs * mem_per_worker_bytes / 1024**3:.1f}GB "
            f"RAM; only {available / 1024**3:.1f}GB currently available. "
            f"Capping n_jobs to {max_workers_by_mem}."
        )
        return max_workers_by_mem
    return n_jobs


def _build_statistics(statistics_cfg):
    """{name: focus_dict_or_None} -> {name: trunct(**focus_dict)_or_None}."""
    return {name: (trunct(**cfg) if cfg is not None else None)
            for name, cfg in statistics_cfg.items()}


def _process_one_sample(sample_index, mu_true, nu_true, rng_seed,
                         fit_config_path, measurement, scan_param, scan_grid,
                         fit_strategy, freeze_params, statistics_cfg,
                         results_path, fieldnames, bounds=None, yield_scale=1.0):
    """(ii)-(iv) for one (mu_true, nu_true) draw: throw a toy, evaluate every
    configured named statistic at the null hypothesis in ONE
    perform_multi_profile_scan call, append the result row."""
    model = _get_cached_model(fit_config_path, measurement, yield_scale)
    statistics = _build_statistics(statistics_cfg)

    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]] = mu_true
    true_param_vec[model["idx_nu"]] = gmm_analytic.pull_from_nu(nu_true)

    rng = np.random.default_rng(rng_seed)
    toy = model["model"].throw_toy(true_param_vec, rng)
    model["model"].set_observed_data(**toy)

    _, stat_values = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, statistics=statistics, nullHypothesis=mu_true,
        bounds=bounds)

    non_finite = [name for name, v in stat_values.items() if not np.isfinite(v)]
    if non_finite:
        logger.warning(f"Non-finite test statistic(s) {non_finite} at sample_index={sample_index}, "
                        f"mu_true={mu_true}, nu_true={nu_true}")

    row = {"sample_index": sample_index, "mu_true": mu_true, "nu_true": nu_true,
           **{f"{name}_value": v for name, v in stat_values.items()}}
    append_result_row(results_path, row, fieldnames)
    return row


def _train_one_qr(y, parameters, qr_cfg, alpha, out_path, thread_count):
    """Train one single-quantile QR model (one statistic, one alpha level)
    and save it. Each alpha level gets its own independent CatBoost model
    (`Quantile:alpha=<alpha>` loss, since `alpha` here is always a bare
    float) rather than one joint multi-output model per statistic --
    CatBoost's `MultiQuantile` loss shares tree splits across every alpha
    level passed to it, which was found to fit the less-dominant quantile
    (1-sigma, smaller pinball-loss magnitude than 2-sigma) systematically
    worse -- see KNOWN_ISSUES.md."""
    algorithm_kwargs = dict(qr_cfg.get("algorithm_kwargs", {}))
    if qr_cfg["algorithm"] == "cat-gb":
        algorithm_kwargs.setdefault("thread_count", thread_count)
    model = train_qr_algorithm(
        test_statistics=y, parameters=parameters,
        algorithm=qr_cfg["algorithm"], alpha=alpha, param_dim=2,
        algorithm_kwargs=algorithm_kwargs)
    model.save_model(out_path)
    return out_path


def save_nll_plot(scan_data, output_dir, output_name, parameter_label, scan_range):
    """Plot one or more (points, nll) scan curves on shared axes and save the figure."""
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(10, 8))

    for item in scan_data:
        plt.plot(
            item['points'], item['nll'],
            label=item['label'], linestyle=item['style'],
            color=item['color'], linewidth=2,
        )

    plt.xlabel(parameter_label, fontsize=20)
    plt.ylabel(r"$-2\Delta \ln L$", fontsize=20)
    plt.legend(fontsize=14, frameon=False)
    plt.xlim(*scan_range)

    hep.atlas.label(data=False, label="Internal", loc=0)

    output_path = os.path.join(output_dir, output_name)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return output_path


_ALPHA_CURVE_COLORS = ["crimson", "steelblue", "darkorange", "seagreen"]


def generate_example_plots(fit_config_path, measurement, grid_points,
                            scan_param, scan_grid, scan_range, fit_strategy, freeze_params,
                            statistics_cfg, alpha_levels, qr_models_dir, plots_dir, bounds=None,
                            yield_scale=1.0):
    """For each (mu_true, nu_true) point on toy_study.py's grid, throw one
    illustrative example toy, compute every configured statistic's NLL scan
    plus the restricted-MLE nu curve in ONE perform_multi_profile_scan call,
    evaluate each statistic's trained per-alpha-level QR models along that
    restricted-MLE trajectory, and save one comparison plot per (grid point,
    statistic)."""
    statistics = _build_statistics(statistics_cfg)
    qr_models = {}
    for name in statistics_cfg:
        for lvl in alpha_levels:
            qr = CatBoostRegressor()
            qr.load_model(os.path.join(qr_models_dir, f"{name}_{lvl['sigma']}sigma_qr_model.cbm"))
            qr_models[(name, lvl['sigma'])] = qr

    model = build_model(fit_config_path, measurement, yield_scale)

    for mu_true, nu_true in grid_points:
        true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
        true_param_vec[model["idx_mu"]] = mu_true
        true_param_vec[model["idx_nu"]] = gmm_analytic.pull_from_nu(nu_true)

        rng = np.random.default_rng()  # one-off illustrative example, not part of the calibration set
        toy = model["model"].throw_toy(true_param_vec, rng)
        model["model"].set_observed_data(**toy)

        _, stat_values, rmle = model["inference"].perform_multi_profile_scan(
            parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
            freeze_params=freeze_params, statistics=statistics, return_rmle=True,
            bounds=bounds)

        # rmle["nu_pull"] is the profiled fit parameter -- convert to physical
        # nu before feeding the QR model, since it was trained on physical
        # nu_true (see main()'s `parameters = df[["mu_true", "nu_true"]]`).
        rmle_nu_physical = gmm_analytic.nu_from_pull(rmle["nu_pull"])
        for name in statistics_cfg:
            scan_data = [
                {'points': scan_grid, 'nll': stat_values[name], 'label': name, 'style': "-", 'color': "black"},
            ]
            for i, lvl in enumerate(alpha_levels):
                crit = qr_models[(name, lvl['sigma'])].predict(np.column_stack([scan_grid, rmle_nu_physical]))  # shape (n_scan,)
                scan_data.append({
                    'points': scan_grid, 'nll': crit,
                    'label': rf"{name} {lvl['sigma']}$\sigma$ (QR)", 'style': ":",
                    'color': _ALPHA_CURVE_COLORS[i % len(_ALPHA_CURVE_COLORS)],
                })
            out_name = f"nll_scan_qr_crit_{name}_mu{mu_true}_nu{nu_true:.3f}.png"
            save_nll_plot(
                scan_data, plots_dir, out_name,
                parameter_label=r'$\mu$' if scan_param == "mu" else scan_param,
                scan_range=scan_range,
            )
            logger.info(f"Saved plot: {os.path.join(plots_dir, out_name)}")


def main():
    args = parse_args()
    config_workflow = load_config(args.config)["train_quantile_regression"]

    seed = args.seed if args.seed is not None else config_workflow["seed"]
    n_samples = args.n_samples if args.n_samples is not None else config_workflow["n_samples"]
    n_jobs_config = args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2)
    if args.n_jobs is not None:
        n_jobs = _select_n_jobs(n_jobs_config)
    else:
        n_jobs = _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config))
    fit_strategy = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    measurement = config_workflow["measurement"]
    if args.model == "nsbi":
        fit_config_path = config_workflow["nsbi_fit_config"]
        bounds = NSBI_BOUNDS
        logger.info(f"--model nsbi: using {fit_config_path}, NSBI_BOUNDS applied.")
    else:
        fit_config_path = config_workflow["histogram_fit_config"]
        bounds = SCAN_BOUNDS

    mu_prior_range = tuple(config_workflow["priors"]["mu"])
    nu_prior_range = tuple(config_workflow["priors"]["nu"])

    ts_config = config_workflow["test_statistics"]
    scan_param = ts_config["scan_parameter"]
    scan_range = tuple(ts_config["scan_range"])
    scan_size = ts_config["scan_size"]
    scan_grid = np.linspace(scan_range[0], scan_range[1], scan_size)
    statistics_cfg = load_statistics_config(ts_config)

    qr_cfg = config_workflow["quantile_regression"]
    alpha_levels = qr_cfg["alpha_levels"]

    def _suffix_nsbi(path):
        """Auto-suffix output paths with '_nsbi' so an NSBI run never
        collides with (or overwrites) the histogram run's outputs. Only
        applied when the caller didn't explicitly override the path."""
        if args.model != "nsbi":
            return path
        root, ext = os.path.splitext(path.rstrip("/"))
        return f"{root}_nsbi{ext}" if ext else f"{path.rstrip('/')}_nsbi/"

    yield_scale = args.yield_scale
    if yield_scale != 1 and args.model == "nsbi":
        raise ValueError("--yield_scale is only supported for the histogram model")
    if yield_scale != 1:
        logger.info(f"Histogram yields scaled by {yield_scale:g} (sample size {1050 * yield_scale:g})")
    results_path = args.results_path if args.results_path is not None else yield_scale_path(
        _suffix_nsbi(config_workflow["output"]["results_path"]), yield_scale)
    models_dir = yield_scale_path(_suffix_nsbi(config_workflow["output"]["models_dir"]), yield_scale)
    plots_dir = yield_scale_path(_suffix_nsbi(config_workflow["output"]["plots_dir"]), yield_scale)

    cap_note = "memory cap skipped (explicit --n_jobs)" if args.n_jobs is not None else "memory-capped"
    logger.info(f"Resolved n_jobs={n_jobs} (from config/CLI value {n_jobs_config}, {cap_note})")
    logger.info(f"{len(statistics_cfg)} named statistics configured: {list(statistics_cfg)}")

    completed = load_completed_samples(results_path)
    fieldnames = ["sample_index", "mu_true", "nu_true"] + [f"{name}_value" for name in statistics_cfg]

    logger.info(f"Drawing {n_samples} (mu, nu) samples from uniform priors "
                f"mu~{mu_prior_range}, nu~{nu_prior_range} (seed={seed})")
    if completed:
        logger.info(f"Resuming: {len(completed)} samples already recorded, will be skipped")

    rng_master = np.random.default_rng(seed)
    mu_draws = rng_master.uniform(mu_prior_range[0], mu_prior_range[1], size=n_samples)
    nu_draws = rng_master.uniform(nu_prior_range[0], nu_prior_range[1], size=n_samples)
    toy_seeds = np.random.SeedSequence(seed).spawn(n_samples)

    todo = [i for i in range(n_samples) if i not in completed]
    logger.info(f"{len(todo)}/{n_samples} samples to process")

    if todo:
        Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
            delayed(_process_one_sample)(
                i, float(mu_draws[i]), float(nu_draws[i]), toy_seeds[i],
                fit_config_path, measurement, scan_param, scan_grid,
                fit_strategy, freeze_params, statistics_cfg,
                results_path, fieldnames, bounds, yield_scale,
            )
            for i in todo
        )

    if args.samples_only:
        logger.info("--samples_only: data generation complete, skipping QR training/plots.")
        return

    logger.info("All samples collected. Training quantile regression models.")
    df = pd.read_csv(results_path)
    parameters = df[["mu_true", "nu_true"]].to_numpy()

    os.makedirs(models_dir, exist_ok=True)

    # One independent single-quantile CatBoost model per (statistic, alpha
    # level) -- see _train_one_qr's docstring / KNOWN_ISSUES.md for why this
    # replaced one joint multi-output model per statistic.
    n_jobs_qr = len(statistics_cfg) * len(alpha_levels)
    inner_threads = max(1, n_jobs // n_jobs_qr)
    qr_jobs = [
        (name, lvl['sigma'], lvl['alpha'],
         os.path.join(models_dir, f"{name}_{lvl['sigma']}sigma_qr_model.cbm"))
        for name in statistics_cfg for lvl in alpha_levels
    ]

    Parallel(n_jobs=min(n_jobs_qr, n_jobs), backend="loky")(
        delayed(_train_one_qr)(df[f"{name}_value"].to_numpy(), parameters, qr_cfg, alpha, path, inner_threads)
        for name, sigma, alpha, path in qr_jobs
    )
    for name, sigma, alpha, path in qr_jobs:
        logger.info(f"Saved {name} {sigma}-sigma quantile regression model: {path}")

    logger.info("Generating example QR-critical-value plots on toy_study's grid.")
    toy_study_grid_cfg = load_config(args.config)["toy_study"]["grid"]
    if "points" in toy_study_grid_cfg:
        toy_grid_points = [tuple(p) for p in toy_study_grid_cfg["points"]]
    else:
        toy_grid_points = [(mu, nu) for mu in toy_study_grid_cfg["mu"] for nu in toy_study_grid_cfg["nu"]]
    generate_example_plots(
        fit_config_path, measurement, toy_grid_points,
        scan_param, scan_grid, scan_range, fit_strategy, freeze_params,
        statistics_cfg, alpha_levels, models_dir, plots_dir, bounds, yield_scale,
    )

    logger.info("train_quantile_regression workflow completed successfully.")


if __name__ == "__main__":
    main()
