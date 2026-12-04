import os

# Must be set before `import jax` -- both here and in any joblib worker
# process, which inherits this from the parent's environment at spawn time.
# The histogram model's per-call compute is tiny enough that GPU dispatch/
# host-sync overhead dominates (benchmarked ~1.7-9.4x slower than CPU for
# this model), so force CPU unconditionally. `setdefault` so an explicit
# external override still wins if GPU ever needs to be tested again.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

# Same reasoning applies to intra-op threading: XLA/BLAS default to spawning
# a thread pool sized to all visible cores *inside every process*. With
# n_jobs joblib worker processes each doing that, the machine gets
# oversubscribed (n_jobs x thread-pool-size threads on a fixed core count),
# and for this workload -- thousands of tiny, sequential per-call NLL
# evaluations inside each Minuit fit, not a few large ops -- the thread
# sync/dispatch overhead swamps the tiny compute, the same effect already
# observed with GPU dispatch above. Confining each worker to single-threaded
# math and leaving all parallelism to joblib's process-level split avoids
# that oversubscription.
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
import sys
# Shared modules (toy_study, ...) live one level up, in scripts/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from toy_study import load_statistics_config, load_scan_bounds, check_toy_fit_consistency

hep.style.use(hep.style.ATLAS)

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Draw (mu, TES) from a uniform prior, throw one toy per draw, "
                     "evaluate LRS/FTS at each toy's own true (null-hypothesis) point, "
                     "and train a quantile regressor for each statistic's 1-sigma "
                     "critical value as a function of (mu, TES). Parallelized across "
                     "CPU cores via joblib (process-based)."
    )
    parser.add_argument(
        "--config", type=str, default="config.pipeline.yaml",
        help="Path to the main pipeline configuration file.",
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
        "--samples_only", action="store_true",
        help="Only run the toy-throwing/test-statistic data-generation phase "
             "and exit -- skip QR training and example-plot generation. For "
             "sharding data generation across independent machines: run this "
             "on each shard (distinct --seed/--results_path), then merge the "
             "resulting CSVs (scripts/merge_qr_shards.py) and do one "
             "un-flagged run to train on the merged data.",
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
    """Append one row to results_path, creating it (with header) if needed.
    The header write uses exclusive-create (O_CREAT|O_EXCL, atomic at the OS
    level) so that when multiple worker processes race to write the very
    first row of a fresh file, only one of them actually writes the header
    -- the rest see FileExistsError and just append their row. (A plain
    `not os.path.exists(...)` check has a real race here: with N workers
    all finishing their first task around the same moment on an empty
    file, more than one can see "doesn't exist yet" and each write its own
    header, corrupting the file with a header row buried mid-file.) Once
    the file exists, a single-line CSV row append is well under the OS's
    atomic-write threshold, so concurrent workers' row writes don't
    interleave/corrupt each other."""
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    if not os.path.exists(results_path):
        try:
            with open(results_path, "x", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        except FileExistsError:
            pass  # another worker won the race and already created it
    with open(results_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def build_model(fit_config_path, measurement):
    """Build the workspace + sbi_parametric_model + inference wrapper for one
    fit config. Mirrors toy_study.py's build_model. Expensive (disk I/O +
    JAX JIT compilation) -- see _get_cached_model for the per-worker-process
    caching that keeps this to once-per-worker under joblib."""
    workspace = nsbi_common_utils.workspace_builder.WorkspaceBuilder(config_path=fit_config_path).build()
    model = nsbi_common_utils.models.sbi_parametric_model(workspace=workspace, measurement_to_fit=measurement)

    list_params, init_values = model.get_model_parameters()
    num_unconstrained        = model.num_unconstrained_param
    idx_mu  = list_params.index("mu_htautau")
    idx_tes = list_params.index("TES")

    inference_obj = nsbi_common_utils.inference.inference(
        model_nll=model.model,
        initial_values=init_values,
        list_parameters=list_params,
        num_unconstrained_params=num_unconstrained,
        model_grad=model.model_grad,
    )

    return {
        "model": model,
        "inference": inference_obj,
        "list_params": list_params,
        "init_values": init_values,
        "idx_mu": idx_mu,
        "idx_tes": idx_tes,
    }


# Module-level, per-process cache: sbi_parametric_model/inference hold JAX-
# compiled callables and device arrays that aren't reliably picklable across
# process boundaries, so joblib workers can't receive a pre-built model from
# the main process. Instead each `loky` worker process (long-lived, services
# many delayed() calls within one Parallel() invocation) builds its own model
# on first use and caches it here for the rest of that process's lifetime.
_worker_model_cache = {}


def _get_cached_model(fit_config_path, measurement):
    key = (fit_config_path, measurement)
    if key not in _worker_model_cache:
        _worker_model_cache[key] = build_model(fit_config_path, measurement)
    return _worker_model_cache[key]


# A single, isolated build_model() call for the histogram model peaks at
# ~2.0GB RSS, measured directly with `/usr/bin/time -v` -- and this is also
# what a *finished* worker sits at steady-state (confirmed by inspecting
# orphaned LokyProcess workers left over from a past crashed run: ~2.1-2.3GB
# RSS each). Since each worker process independently builds its own copy
# (see _get_cached_model) and then holds that model resident for the rest
# of the run, steady-state memory scales as roughly n_jobs * this figure --
# with enough workers, the *sum* of everyone's resident model can exceed
# system RAM even though no single build is expensive. (An earlier version
# of this constant was set to 6GB based on a since-revised read of a
# concurrent-build OOM; the actual mechanism is workers accumulating
# resident memory as they each finish building, not a transient spike
# during simultaneous building -- see the build-serialization semaphore in
# perform_construction_study.py for that separate, transient-spike
# mitigation.) 3GB adds a margin over the measured ~2GB for the transient
# cost during a worker's own build; if OOMs still occur, raise it further
# (or lower _MEM_SAFETY_FRACTION) for your machine.
_EST_MEM_PER_WORKER_BYTES = 3.0 * 1024**3
_MEM_SAFETY_FRACTION = 0.6  # use at most this fraction of currently available RAM


def _cap_n_jobs_by_memory(n_jobs, mem_per_worker_bytes=_EST_MEM_PER_WORKER_BYTES,
                           safety_fraction=_MEM_SAFETY_FRACTION):
    """Cap n_jobs so that n_jobs * mem_per_worker_bytes doesn't exceed a safe
    fraction of currently available RAM, since each joblib worker
    independently loads its own full model copy (see _get_cached_model's
    docstring for why models can't be shared across worker processes)."""
    available = psutil.virtual_memory().available
    budget = available * safety_fraction
    max_workers_by_mem = max(1, int(budget // mem_per_worker_bytes))
    if n_jobs > max_workers_by_mem:
        logger.warning(
            f"Requested n_jobs={n_jobs} would need ~{n_jobs * mem_per_worker_bytes / 1024**3:.1f}GB "
            f"RAM (each worker independently loads its own model copy, ~"
            f"{mem_per_worker_bytes / 1024**3:.1f}GB/worker estimated); only "
            f"{available / 1024**3:.1f}GB currently available. Capping n_jobs to {max_workers_by_mem}."
        )
        return max_workers_by_mem
    return n_jobs


def _build_statistics(statistics_cfg):
    """{name: focus_dict_or_None} -> {name: trunct(**focus_dict)_or_None}.
    Built inside the worker (not passed as live objects) since frozen scipy
    distributions aren't reliably picklable across joblib's process boundary."""
    return {name: (trunct(**cfg) if cfg is not None else None)
            for name, cfg in statistics_cfg.items()}


def _process_one_sample(sample_index, mu_true, tes_true, rng_seed,
                         fit_config_path, measurement, scan_param, scan_grid,
                         fit_strategy, freeze_params, statistics_cfg,
                         results_path, fieldnames, bounds=None):
    """(ii)-(iv) for one (mu_true, tes_true) draw: throw a toy, evaluate every
    configured named statistic at the null hypothesis in ONE
    perform_multi_profile_scan call (shares the restricted-MLE fits across
    all of them instead of re-scanning per statistic), append the result
    row. Runs inside a joblib worker (process or the calling process itself
    if n_jobs=1) -- takes only picklable arguments, never the model object."""
    model = _get_cached_model(fit_config_path, measurement)
    statistics = _build_statistics(statistics_cfg)

    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]]  = mu_true
    true_param_vec[model["idx_tes"]] = tes_true
    check_toy_fit_consistency(model, true_param_vec, freeze_params, bounds)

    # (ii) throw one toy at this true point
    rng = np.random.default_rng(rng_seed)
    toy = model["model"].throw_toy(true_param_vec, rng)
    model["model"].set_observed_data(**toy)

    # (iii) evaluate every configured statistic at the null hypothesis (mu_true)
    _, stat_values = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
        freeze_params=freeze_params, statistics=statistics, nullHypothesis=mu_true, bounds=bounds)

    non_finite = [name for name, v in stat_values.items() if not np.isfinite(v)]
    if non_finite:
        logger.warning(f"Non-finite test statistic(s) {non_finite} at sample_index={sample_index}, "
                        f"mu_true={mu_true}, tes_true={tes_true}")

    # (iv) save (mu, nu, {name: test stat}) row
    row = {"sample_index": sample_index, "mu_true": mu_true, "tes_true": tes_true,
           **{f"{name}_value": v for name, v in stat_values.items()}}
    append_result_row(results_path, row, fieldnames)
    return row


def _train_one_qr(y, parameters, qr_cfg, out_path, thread_count):
    """Train one QR model (LRS or FTS) and save it. Runs as one of the 2
    concurrent joblib jobs in main()."""
    algorithm_kwargs = dict(qr_cfg.get("algorithm_kwargs", {}))
    if qr_cfg["algorithm"] == "cat-gb":
        # CatBoost-specific internal multi-threading -- sized by the caller so
        # 2 concurrent training jobs don't oversubscribe the machine's cores.
        algorithm_kwargs.setdefault("thread_count", thread_count)
    model = train_qr_algorithm(
        test_statistics=y, parameters=parameters,
        algorithm=qr_cfg["algorithm"], alpha=qr_cfg["alpha"], param_dim=2,
        algorithm_kwargs=algorithm_kwargs)
    model.save_model(out_path)  # CatBoost-specific; revisit if algorithm becomes configurable
    return out_path


def save_nll_plot(scan_data, output_dir, output_name, parameter_label, scan_range):
    """Plot one or more (points, nll) scan curves on shared axes and save the
    figure. Adapted from parameter_fitting.py's save_nll_plot, generalized to
    take an explicit output filename and x-axis range instead of hardcoding
    both to the single-scan use case there."""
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
    plt.xlim(*scan_range)  # y-axis auto-scaled: FTS and the QR-critical
                            # curves aren't bounded to a fixed [0, 8] range

    hep.atlas.label(data=False, label="Internal", loc=0)

    output_path = os.path.join(output_dir, output_name)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return output_path


_ALPHA_CURVE_COLORS = ["crimson", "steelblue", "darkorange", "seagreen"]


def generate_example_plots(fit_config_path, measurement, grid_points,
                            scan_param, scan_grid, scan_range, fit_strategy, freeze_params,
                            statistics_cfg, alpha_levels, qr_models_dir, plots_dir, bounds=None):
    """For each (mu_true, tes_true) point on toy_study.py's grid, throw one
    illustrative example toy, compute every configured statistic's NLL scan
    plus the restricted-MLE TES curve in ONE perform_multi_profile_scan call
    (return_rmle=True -- no separate/redundant fitting loop, shared across
    all statistics), evaluate each statistic's trained (multi-alpha) QR
    model along that restricted-MLE trajectory, and save one comparison
    plot PER (grid point, statistic) -- with 10 named statistics x 2 alpha
    levels, putting everything on one figure would be illegible, so each
    statistic gets its own raw-curve-plus-its-alpha-crit-curves plot."""
    statistics = _build_statistics(statistics_cfg)
    qr_models = {}
    for name in statistics_cfg:
        qr = CatBoostRegressor()
        qr.load_model(os.path.join(qr_models_dir, f"{name}_qr_model.cbm"))
        qr_models[name] = qr

    model = build_model(fit_config_path, measurement)

    for mu_true, tes_true in grid_points:
        true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
        true_param_vec[model["idx_mu"]]  = mu_true
        true_param_vec[model["idx_tes"]] = tes_true

        rng = np.random.default_rng()  # one-off illustrative example, not part of the calibration set
        toy = model["model"].throw_toy(true_param_vec, rng)
        model["model"].set_observed_data(**toy)

        _, stat_values, rmle = model["inference"].perform_multi_profile_scan(
            parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
            freeze_params=freeze_params, statistics=statistics, return_rmle=True, bounds=bounds)

        for name in statistics_cfg:
            crit = qr_models[name].predict(np.column_stack([scan_grid, rmle["TES"]]))  # shape (n_scan, n_alpha)
            scan_data = [
                {'points': scan_grid, 'nll': stat_values[name], 'label': name, 'style': "-", 'color': "black"},
            ]
            for i, lvl in enumerate(alpha_levels):
                scan_data.append({
                    'points': scan_grid, 'nll': crit[:, i],
                    'label': rf"{name} {lvl['sigma']}$\sigma$ (QR)", 'style': ":",
                    'color': _ALPHA_CURVE_COLORS[i % len(_ALPHA_CURVE_COLORS)],
                })
            out_name = f"nll_scan_qr_crit_{name}_mu{mu_true}_tes{tes_true}.png"
            save_nll_plot(
                scan_data, plots_dir, out_name,
                parameter_label=r'$\mu_{h\tau\tau}$' if scan_param == "mu_htautau" else scan_param,
                scan_range=scan_range,
            )
            logger.info(f"Saved plot: {os.path.join(plots_dir, out_name)}")


def main():
    args = parse_args()
    config_workflow = load_config(args.config)["train_quantile_regression"]

    seed          = args.seed if args.seed is not None else config_workflow["seed"]
    n_samples     = args.n_samples if args.n_samples is not None else config_workflow["n_samples"]
    n_jobs_config = args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2)
    if args.n_jobs is not None:
        # Explicit --n_jobs: trust the user's judgment and skip the memory
        # safety cap -- see perform_construction_study.py's identical logic
        # for the full reasoning. Only the config-derived default gets
        # auto-capped.
        n_jobs = _select_n_jobs(n_jobs_config)
    else:
        n_jobs = _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config))
    fit_strategy  = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    measurement   = config_workflow["measurement"]
    fit_config_path = config_workflow["histogram_fit_config"]
    # The construction study's profile bounds: the QR is applied at TES_hat(mu) profiled within them.
    bounds = load_scan_bounds(load_config(args.config)["construction_study"])
    logger.info(f"Profile bounds: {bounds}")

    mu_prior_range  = tuple(config_workflow["priors"]["mu_htautau"])
    tes_prior_range = tuple(config_workflow["priors"]["TES"])

    ts_config  = config_workflow["test_statistics"]
    scan_param = ts_config["scan_parameter"]
    scan_range = tuple(ts_config["scan_range"])
    scan_size  = ts_config["scan_size"]
    scan_grid  = np.linspace(scan_range[0], scan_range[1], scan_size)
    statistics_cfg = load_statistics_config(ts_config)

    qr_cfg      = config_workflow["quantile_regression"]
    alpha_levels = qr_cfg["alpha_levels"]
    alphas       = [lvl["alpha"] for lvl in alpha_levels]

    results_path = args.results_path if args.results_path is not None else config_workflow["output"]["results_path"]
    models_dir   = config_workflow["output"]["models_dir"]
    plots_dir    = config_workflow["output"]["plots_dir"]

    cap_note = "memory cap skipped (explicit --n_jobs)" if args.n_jobs is not None else "memory-capped"
    logger.info(f"Resolved n_jobs={n_jobs} (from config/CLI value {n_jobs_config}, {cap_note})")
    logger.info(f"{len(statistics_cfg)} named statistics configured: {list(statistics_cfg)}")

    # --- (i)-(iv): draw (mu, TES), throw a toy per draw, evaluate every
    # configured statistic at the null, save -- parallelized across CPU
    # cores via joblib ---
    completed = load_completed_samples(results_path)
    fieldnames = ["sample_index", "mu_true", "tes_true"] + [f"{name}_value" for name in statistics_cfg]

    logger.info(f"Drawing {n_samples} (mu, TES) samples from uniform priors "
                f"mu~{mu_prior_range}, TES~{tes_prior_range} (seed={seed})")
    if completed:
        logger.info(f"Resuming: {len(completed)} samples already recorded, will be skipped")

    # One RNG stream, reproducible regardless of resume point or worker count:
    # draw (mu, TES) for every sample_index up front, and spawn a SeedSequence
    # per sample_index (picklable, designed by numpy for exactly this parallel
    # worker distribution use case) so results don't depend on execution order.
    rng_master = np.random.default_rng(seed)
    mu_draws  = rng_master.uniform(mu_prior_range[0], mu_prior_range[1], size=n_samples)
    tes_draws = rng_master.uniform(tes_prior_range[0], tes_prior_range[1], size=n_samples)
    toy_seeds = np.random.SeedSequence(seed).spawn(n_samples)

    todo = [i for i in range(n_samples) if i not in completed]
    logger.info(f"{len(todo)}/{n_samples} samples to process")

    if todo:
        Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
            delayed(_process_one_sample)(
                i, float(mu_draws[i]), float(tes_draws[i]), toy_seeds[i],
                fit_config_path, measurement, scan_param, scan_grid,
                fit_strategy, freeze_params, statistics_cfg,
                results_path, fieldnames, bounds,
            )
            for i in todo
        )

    if args.samples_only:
        logger.info("--samples_only: data generation complete, skipping QR training/plots.")
        return

    # --- (v): train one (multi-alpha) QR model per named statistic, all
    # concurrently, each internally multi-threaded ---
    logger.info("All samples collected. Training quantile regression models.")
    df = pd.read_csv(results_path)
    parameters = df[["mu_true", "tes_true"]].to_numpy()

    os.makedirs(models_dir, exist_ok=True)

    # Split available cores between the N concurrent outer training jobs so
    # each CatBoost fit's internal thread_count doesn't oversubscribe.
    n_stats = len(statistics_cfg)
    inner_threads = max(1, n_jobs // n_stats)
    qr_paths = {name: os.path.join(models_dir, f"{name}_qr_model.cbm") for name in statistics_cfg}
    qr_cfg_multi_alpha = {**qr_cfg, "alpha": alphas}

    Parallel(n_jobs=min(n_stats, n_jobs), backend="loky")(
        delayed(_train_one_qr)(df[f"{name}_value"].to_numpy(), parameters, qr_cfg_multi_alpha, path, inner_threads)
        for name, path in qr_paths.items()
    )
    for name, path in qr_paths.items():
        logger.info(f"Saved {name} quantile regression model ({len(alphas)} alpha levels): {path}")

    # --- example plots: QR-predicted critical-value curves (via restricted
    # MLE) overlaid on example scans, on toy_study.py's grid ---
    logger.info("Generating example QR-critical-value plots on toy_study's grid.")
    toy_study_grid_cfg = load_config(args.config)["toy_study"]["grid"]
    if "points" in toy_study_grid_cfg:
        toy_grid_points = [tuple(p) for p in toy_study_grid_cfg["points"]]
    else:
        toy_grid_points = [(mu, tes) for mu in toy_study_grid_cfg["mu_htautau"] for tes in toy_study_grid_cfg["TES"]]
    generate_example_plots(
        fit_config_path, measurement, toy_grid_points,
        scan_param, scan_grid, scan_range, fit_strategy, freeze_params,
        statistics_cfg, alpha_levels, models_dir, plots_dir, bounds,
    )

    logger.info("train_quantile_regression workflow completed successfully.")


if __name__ == "__main__":
    main()
