"""perform_construction_study.py with asymptotic critical values in place of the trained quantile
regression (histogram model only).

Everything that defines the study is taken unchanged from perform_construction_study.py and its
`construction_study` config block: seed and per-toy seeds (so each toy is identical to the QR run's,
and the two runs are paired toy by toy), the true (mu_htautau, TES) grid, n_toys, the named
statistics, the scan grid, SCAN_BOUNDS, MU_FLOOR, _construct_ci, the results-CSV columns, and the
summaries and boxplots (summarize_and_plot). Only the critical value at each scan point mu_i changes,
from QR(mu_i, TES_hat(mu_i)) to (see nsbi_common_utils.asymptotics):

  - LRS: chi2_1^{-1}(alpha) (Wilks);
  - FTS: chi2_1^{-1}(alpha) + log 2 pi - log J_e(theta_hat(mu_i)) + 2 log f(mu_i), with theta_hat(mu_i)
    the restricted MLE of all parameters at mu_i, J_e the effective Fisher information of mu_htautau
    against all other parameters of the binned model (mu_ttbar, mu_ztautau, TES; JES held at nominal),
    and f the statistic's focus density.

Outputs are the construction_study paths with "_asymptotic" inserted. The script also draws
cutoffs_asymptotic_vs_qr_{sigma}sigma.png: for every statistic, the asymptotic and QR critical values
vs. mu_htautau at each true TES of the grid (formula at theta = (mu_htautau, TES) with the other
parameters nominal; QR at its features (mu_htautau, TES)).

--yield_scale s runs the whole study with every histogram yield multiplied by s (s times the nominal
sample size, workspace_builder.scale_workspace via toy_study.build_model), with the same seeds, so
toy (mu, TES, i) is the scaled version of the QR run's toy; outputs get an "_x{s}" suffix. The QR
comparison figure needs QR models trained at the same scale (qr_models_dir + "_x{s}") and is
skipped otherwise.

--approximation picks the FTS asymptotic cutoff(s): "wide" (default; the formula above, C_A, the
wide-focus Laplace approximation, asymptotics.fts_cutoff) or "product" (C_B, the Gaussian-product
approximation for a focus about as wide as the likelihood, asymptotics.fts_cutoff_gaussian_product,
with the focus moment-matched to a Gaussian). Several can be given: each toy is scanned once, and
every approximation's intervals are built from that scan and written to its own outputs (each
resumed independently). Non-default approximations write to "_asymptotic_{approximation}" paths
instead of "_asymptotic".

"asimov" is C_S, the Asimov-width cutoff ("New cutoff" note; asymptotics.fts_cutoffs_asimov): per scan
point mu_i, the profile KL K(mu) of the Asimov data at theta_hat(mu_i) (profiled within SCAN_BOUNDS,
like the observed scan) gives the Asimov FTS lam_fA on the scan grid, the Asimov width s_A solves
T_s(mu_i; 0) = lam_fA, and the cutoff is the quantile of T_{s_A}(mu_i; Z): closed form (eq. (1)) for a
Gaussian (df = inf) focus, exact grid computation for the Student-t foci. LRS stays Wilks.

--scan_bounds NAME=LO,HI overrides the profile bounds (config scan_bounds, default SCAN_BOUNDS) for both
the observed scan and the Asimov profile, with outputs suffixed by the overridden bounds (e.g.
"_bTES-2to2"); --cells restricts the run to some (mu, TES) grid points with the full grid's toy seeds.

Splitting one study across hosts (the CSVs are appended to, which is unsafe from several hosts over NFS):
run each host's share with --cells and its own --output_tag TAG, which writes only the results CSV, to
"<results>_part-TAG.csv" (no summaries). Then --merge_parts concatenates every part into the main results
CSV (dropping duplicate toys), moves the parts to a parts/ directory next to it, and writes the
summaries and plots as --plot_only does.
"""

import os

# Same CPU/threading setup as perform_construction_study.py. Must be set before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gc
import glob
import argparse
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib.externals.loky import get_reusable_executor
from concurrent.futures import as_completed
from catboost import CatBoostRegressor
from multiprocessing import Manager

from nsbi_common_utils import asymptotics
from nsbi_common_utils.quantile_regression import _select_n_jobs
import sys
# Shared modules (toy_study, ...) live one level up, in scripts/; the QR modules this study reuses
# (train_quantile_regression, perform_construction_study) in scripts/quantile_regression/.
_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import (build_model, load_config, append_result_row, load_statistics_config, yield_scale_path,
                       insert_suffix, check_toy_fit_consistency)
from train_quantile_regression import _cap_n_jobs_by_memory, _build_statistics
import perform_construction_study as qr_study
from perform_construction_study import (
    SCAN_BOUNDS, MU_FLOOR, _MAX_CONCURRENT_BUILDS, _GC_EVERY_N_TOYS, _init_worker, _construct_ci,
    load_completed, summarize_and_plot, add_bounds_and_cells_args, load_scan_bounds, scan_bounds_suffix,
    parse_cells,
)
from sample_size_scaling import _parse_name

logger = logging.getLogger(__name__)

QR_COLOR = "#52514e"
APPROXIMATION_LABEL = {"wide": "$C_A$", "product": "$C_B$", "asimov": "$C_S$"}
FORMULA_COLOR = "#2a78d6"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Construction/coverage study with asymptotic (Wilks / eq. 9) critical values "
                    "instead of QR; otherwise identical to perform_construction_study.py."
    )
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--n_toys", type=int, default=None, help="Override the config's n_toys.")
    parser.add_argument("--n_jobs", type=int, default=None,
                        help="Override the config's n_jobs (an explicit value skips the memory cap).")
    parser.add_argument("--yield_scale", type=float, default=1.0,
                        help="Multiply every histogram yield by this factor (sample size x yield_scale); "
                             "outputs get an '_x{yield_scale}' suffix.")
    parser.add_argument("--approximation", choices=["wide", "product", "asimov"], nargs="+", default=["asimov"],
                        help="FTS cutoff(s): Asimov-width C_S (default; the only one reported since 2026-10-14), "
                             "wide-focus C_A and/or Gaussian-product C_B. Several are computed from the same scan "
                             "per toy, each written to its own outputs.")
    parser.add_argument("--plot_only", action="store_true",
                        help="Only redo the summaries, boxplots and cutoff comparison from the results CSV.")
    parser.add_argument("--output_tag", type=str, default=None,
                        help="Write the results to '<results>_part-TAG' and skip the summaries (one host's share "
                             "of a split run; see --merge_parts).")
    parser.add_argument("--merge_parts", action="store_true",
                        help="Merge every '<results>_part-*' CSV into the main results, then summarize and plot.")
    add_bounds_and_cells_args(parser)
    return parser.parse_args()


def merge_parts(results_path):
    """Concatenate results_path (if present) and every '<results_path>_part-*' CSV into results_path,
    dropping duplicate (mu_true, tes_true, toy_index) rows, and move the parts to a parts/ directory."""
    root, ext = os.path.splitext(results_path)
    parts = sorted(glob.glob(f"{root}_part-*{ext}"))
    if not parts:
        logger.info(f"No parts to merge for {results_path}.")
        return
    frames = ([pd.read_csv(results_path)] if os.path.exists(results_path) else []) + [pd.read_csv(p) for p in parts]
    merged = pd.concat(frames, ignore_index=True).drop_duplicates(["mu_true", "tes_true", "toy_index"])
    merged.to_csv(results_path, index=False)
    parts_dir = os.path.join(os.path.dirname(results_path), "parts")
    os.makedirs(parts_dir, exist_ok=True)
    for p in parts:
        os.replace(p, os.path.join(parts_dir, os.path.basename(p)))
    logger.info(f"Merged {len(parts)} parts into {results_path} ({len(merged)} toys); parts moved to {parts_dir}.")


def asymptotic_path(path, yield_scale=1.0, approximation="wide"):
    """construction_study output path -> its asymptotic counterpart: "_asymptotic" inserted before the
    extension (or appended to a directory; "_asymptotic_{approximation}" for a non-default
    approximation), then "_x{yield_scale}" for yield_scale != 1."""
    suffix = "_asymptotic" if approximation == "wide" else f"_asymptotic_{approximation}"
    root, ext = os.path.splitext(path.rstrip("/"))
    path = f"{root}{suffix}{ext}" if ext else f"{path.rstrip('/')}{suffix}"
    return yield_scale_path(path, yield_scale)


_focus_moments_cache = {}


def _focus_moments(focus):
    """asymptotics.focus_moments, cached per focus configuration (it is needed for every toy)."""
    key = tuple(sorted(focus.kwds.items()))
    if key not in _focus_moments_cache:
        _focus_moments_cache[key] = asymptotics.focus_moments(focus)
    return _focus_moments_cache[key]


def asymptotic_crit(model, theta_hat, scan_grid, statistics, alpha, approximation="wide", nodes=None,
                    bounds=SCAN_BOUNDS):
    """{name: critical value at every scan point} at level alpha. theta_hat: (n_scan, P) restricted
    MLE of all parameters (ordered as model["list_params"]) at each scan point. FTS cutoffs use the
    wide-focus (C_A), Gaussian-product (C_B) or Asimov-width (C_S) approximation. For C_S, ``nodes`` is
    the observed statistic's scan grid (the quadrature nodes; default ``scan_grid``), and ``scan_grid``
    the tested points, which must match theta_hat's rows."""
    if approximation == "asimov":
        return asimov_crit(model, theta_hat, scan_grid if nodes is None else nodes, statistics, [alpha],
                           bounds)[float(alpha)]
    log_je = np.log(asymptotics.effective_information(
        asymptotics.expected_information(model["model"], theta_hat), model["idx_mu"]))
    crit = {}
    for name, focus in statistics.items():
        if focus is None:
            crit[name] = np.full(len(scan_grid), asymptotics.wilks_cutoff(alpha))
        else:
            if approximation == "wide":
                crit[name] = asymptotics.fts_cutoff(alpha, log_je, focus.logpdf(scan_grid))
            else:
                crit[name] = asymptotics.fts_cutoff_gaussian_product(alpha, log_je, scan_grid, *_focus_moments(focus))
    return crit


def asimov_crit(model, theta_hat, nodes, statistics, alphas, bounds=SCAN_BOUNDS):
    """{alpha: {name: C_S at every row of theta_hat}} (asymptotics.fts_cutoffs_asimov), with the Asimov
    profile bounded like the observed scan (`bounds`). K does not depend on alpha, so callers
    needing several levels should pass them all at once."""
    return asymptotics.fts_cutoffs_asimov(model["model"], theta_hat, nodes, statistics, alphas,
                                          model["idx_mu"], bounds=bounds)


_worker_cache = {}
_toys_since_gc = 0


def _get_cached_model(fit_config_path, measurement, yield_scale=1.0):
    key = (fit_config_path, measurement, yield_scale)
    if key not in _worker_cache:
        if qr_study._build_semaphore is not None:  # set in each worker by _init_worker
            with qr_study._build_semaphore:
                _worker_cache[key] = build_model(fit_config_path, measurement, yield_scale)
        else:
            _worker_cache[key] = build_model(fit_config_path, measurement, yield_scale)
    return _worker_cache[key]


def _process_one_toy(mu_true, tes_true, toy_index, rng_seed,
                      fit_config_path, measurement, scan_param, scan_grid,
                      fit_strategy, freeze_params, statistics_cfg, alpha_levels,
                      results_paths, fieldnames, yield_scale=1.0, bounds=SCAN_BOUNDS):
    """One toy at one grid point: throw it (same seed as the QR run), scan every statistic in one
    perform_multi_profile_scan call, and for each {approximation: results_path} in results_paths (the
    approximations still missing this toy) build one interval per (statistic, level) from that
    approximation's critical values and append the row to its results file. Periodic gc.collect()
    as in perform_construction_study.py."""
    global _toys_since_gc
    model = _get_cached_model(fit_config_path, measurement, yield_scale)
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
    theta_hat = np.column_stack([rmle[name] for name in model["list_params"]])  # (n_scan, P)

    asimov = (asimov_crit(model, theta_hat, scan_grid, statistics, [lvl["alpha"] for lvl in alpha_levels], bounds)
              if "asimov" in results_paths else None)
    for approximation, results_path in results_paths.items():
        row = {"mu_true": mu_true, "tes_true": tes_true, "toy_index": toy_index}
        for lvl in alpha_levels:
            crit = (asimov[float(lvl["alpha"])] if approximation == "asimov" else
                    asymptotic_crit(model, theta_hat, scan_grid, statistics, lvl["alpha"], approximation,
                                    bounds=bounds))
            for name in statistics:
                lo, hi, length, covered = _construct_ci(scan_points, stat_values[name], crit[name], mu_true, floor=MU_FLOOR)
                prefix = f"{name}_{lvl['sigma']}sigma"
                row[f"{prefix}_lower"] = lo
                row[f"{prefix}_upper"] = hi
                row[f"{prefix}_length"] = length
                row[f"{prefix}_covered"] = covered
        append_result_row(results_path, row, fieldnames)

    _toys_since_gc += 1
    if _toys_since_gc >= _GC_EVERY_N_TOYS:
        _toys_since_gc = 0
        gc.collect()


def plot_cutoff_comparison(model, statistics_cfg, alpha_levels, mu_grid, tes_grid, scan_grid,
                           qr_models_dir, plots_dir, approximation="wide", bounds=SCAN_BOUNDS):
    """Per level: one panel per statistic (LRS on its own row, then FTS with rows = focus std and
    columns = focus df), asymptotic (blue) and QR (grey) critical values vs. mu_htautau at each true
    TES; panels in a row (one focus std) share a y-axis."""
    statistics = _build_statistics(statistics_cfg)
    mu = scan_grid[(scan_grid >= min(mu_grid)) & (scan_grid <= max(mu_grid))]
    fts_names = [name for name, cfg in statistics_cfg.items() if cfg is not None]
    std_df = {name: _parse_name(name) for name in fts_names}
    stds = sorted({s for s, _ in std_df.values()})
    dfs = sorted({d for _, d in std_df.values()})
    nrows, ncols = 1 + len(stds), len(dfs)
    slots = {"LRS": (0, 0), **{name: (1 + stds.index(s), dfs.index(d)) for name, (s, d) in std_df.items()}}

    # One multi-quantile QR model per statistic; column i of predict() is alpha_levels[i].
    qr_models = {}
    for name in slots:
        qr = CatBoostRegressor()
        qr.load_model(os.path.join(qr_models_dir, f"{name}_qr_model.cbm"))
        qr_models[name] = qr

    for i_lvl, lvl in enumerate(alpha_levels):
        with plt.style.context("default"):
            fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), sharex=True, sharey="row",
                                     squeeze=False)
            for ax in axes.flat:
                ax.set_visible(False)
            for name, (r, c) in slots.items():
                ax = axes[r, c]
                ax.set_visible(True)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                for tes in tes_grid:
                    theta = np.tile(np.asarray(model["init_values"], float), (len(mu), 1))
                    theta[:, model["idx_mu"]] = mu
                    theta[:, model["idx_tes"]] = tes
                    formula = asymptotic_crit(model, theta, mu, {name: statistics[name]}, lvl["alpha"], approximation,
                                              nodes=scan_grid, bounds=bounds)[name]
                    qr = qr_models[name].predict(np.column_stack([mu, np.full(len(mu), tes)]))[:, i_lvl]
                    ax.plot(mu, qr, color=QR_COLOR, linewidth=1.0)
                    ax.plot(mu, formula, color=FORMULA_COLOR, linewidth=1.2)
                ax.set_title(name, fontsize=9)
                ax.grid(axis="y", color="0.9", linewidth=0.6)
                ax.tick_params(labelsize=8, labelbottom=True, labelleft=True)
                ax.set_xlabel(r"$\mu_{h\tau\tau}$", fontsize=9)
                if c == 0:
                    ax.set_ylabel(f"{lvl['sigma']}$\\sigma$ cutoff", fontsize=9)
            handles = [plt.Line2D([], [], color=QR_COLOR, linewidth=1.0, label="QR, one line per true TES"),
                       plt.Line2D([], [], color=FORMULA_COLOR, linewidth=1.2,
                                  label=f"asymptotic (Wilks / {APPROXIMATION_LABEL[approximation]}), one line per true TES")]
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / fig.get_figheight()))
            fig.suptitle(f"Critical values at {lvl['sigma']}$\\sigma$: asymptotic vs. QR "
                         f"(true TES $\\in$ {{{', '.join(f'{t:g}' for t in tes_grid)}}})",
                         fontsize=11, y=1 - 0.1 / fig.get_figheight(), va="top")
            fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=9, frameon=False,
                       bbox_to_anchor=(0.5, 1 - 0.45 / fig.get_figheight()))
            os.makedirs(plots_dir, exist_ok=True)
            out_path = os.path.join(plots_dir, f"cutoffs_asymptotic_vs_qr_{lvl['sigma']}sigma.png")
            fig.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
        logger.info(f"Saved plot: {out_path}")


def main():
    args = parse_args()
    full_config = load_config(args.config)
    config_workflow = full_config["construction_study"]

    seed = config_workflow["seed"]
    n_toys = args.n_toys if args.n_toys is not None else config_workflow["n_toys"]
    fit_strategy = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    mu_grid = config_workflow["grid"]["mu_htautau"]
    tes_grid = config_workflow["grid"]["TES"]
    measurement = config_workflow["measurement"]
    fit_config_path = config_workflow["histogram_fit_config"]

    ts_config = config_workflow["test_statistics"]
    scan_param = ts_config["scan_parameter"]
    scan_grid = np.linspace(ts_config["scan_range"][0], ts_config["scan_range"][1], ts_config["scan_size"])
    statistics_cfg = load_statistics_config(ts_config)
    statistic_names = list(statistics_cfg)
    alpha_levels = full_config["train_quantile_regression"]["quantile_regression"]["alpha_levels"]

    yield_scale = args.yield_scale
    if yield_scale != 1:
        logger.info(f"Histogram yields scaled by {yield_scale:g}")

    bounds = load_scan_bounds(config_workflow, args.scan_bounds)
    suffix = scan_bounds_suffix(config_workflow, bounds)
    cells = parse_cells(args.cells)
    logger.info(f"Profile bounds: {bounds}" + (f" (outputs suffixed {suffix})" if suffix else ""))

    output = config_workflow["output"]
    approximations = list(dict.fromkeys(args.approximation))
    paths = {approx: {
        "results": insert_suffix(asymptotic_path(output["results_path"], yield_scale, approx), suffix),
        "summary": insert_suffix(asymptotic_path(output["summary_path"], yield_scale, approx), suffix),
        "paired": insert_suffix(asymptotic_path(output.get(
            "paired_summary_path", os.path.join(os.path.dirname(output["summary_path"]), "paired_construction_summary.csv")),
            yield_scale, approx), suffix),
        "plots": insert_suffix(asymptotic_path(output["plots_dir"], yield_scale, approx), suffix),
    } for approx in approximations}
    if args.output_tag:
        for approx in approximations:
            paths[approx]["results"] = insert_suffix(paths[approx]["results"], f"_part-{args.output_tag}")
    if args.merge_parts:
        for approx in approximations:
            merge_parts(paths[approx]["results"])
    qr_models_dir = yield_scale_path(config_workflow["qr_models_dir"], yield_scale)

    if not (args.plot_only or args.merge_parts):
        n_jobs_config = args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2)
        if args.n_jobs is not None:
            n_jobs = _select_n_jobs(n_jobs_config)
            logger.info(f"Resolved n_jobs={n_jobs} (explicit --n_jobs={n_jobs_config}, memory cap skipped)")
        else:
            n_jobs = _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config))
            logger.info(f"Resolved n_jobs={n_jobs} (from config value {n_jobs_config}, memory-capped)")

        # Same seeding as perform_construction_study.py: one child seed per (grid point, toy) in this
        # order, so toy (mu, TES, i) here is the QR run's toy (mu, TES, i).
        grid_points = [(mu, tes) for mu in mu_grid for tes in tes_grid]
        n_total = len(grid_points) * n_toys
        child_seeds = np.random.SeedSequence(seed).spawn(n_total)

        completed = {approx: load_completed(paths[approx]["results"]) for approx in approximations}
        fieldnames = ["mu_true", "tes_true", "toy_index"]
        for name in statistic_names:
            for lvl in alpha_levels:
                prefix = f"{name}_{lvl['sigma']}sigma"
                fieldnames += [f"{prefix}_lower", f"{prefix}_upper", f"{prefix}_length", f"{prefix}_covered"]

        tasks = []
        flat_counter = 0
        for mu_true, tes_true in grid_points:
            for toy_index in range(n_toys):
                rng_seed = child_seeds[flat_counter]
                flat_counter += 1
                if cells is not None and (mu_true, tes_true) not in cells:
                    continue
                missing = {approx: paths[approx]["results"] for approx in approximations
                           if (mu_true, tes_true, toy_index) not in completed[approx]}
                if missing:
                    tasks.append((mu_true, tes_true, toy_index, rng_seed, missing))
        logger.info(f"Grid: {len(grid_points)} points x {n_toys} toys = {n_total} total toys; "
                    f"{len(tasks)} to process (already recorded: "
                    f"{ {approx: len(completed[approx]) for approx in approximations} })")

        if tasks:
            with Manager() as manager:
                build_semaphore = manager.Semaphore(_MAX_CONCURRENT_BUILDS)
                executor = get_reusable_executor(max_workers=n_jobs, initializer=_init_worker,
                                                 initargs=(build_semaphore,), reuse=True)
                futures = [
                    executor.submit(
                        _process_one_toy, mu_true, tes_true, toy_index, rng_seed,
                        fit_config_path, measurement, scan_param, scan_grid,
                        fit_strategy, freeze_params, statistics_cfg, alpha_levels,
                        missing, fieldnames, yield_scale, bounds,
                    )
                    for mu_true, tes_true, toy_index, rng_seed, missing in tasks
                ]
                n_done = 0
                for future in as_completed(futures):
                    future.result()
                    n_done += 1
                    if n_done % 10 == 0 or n_done == len(futures):
                        logger.info(f"Completed {n_done}/{len(futures)} toys")

    if args.output_tag:
        logger.info(f"Part {args.output_tag} done; merge with --merge_parts once every part has finished.")
        return
    model = None
    for approx in approximations:
        logger.info(f"Aggregating summary statistics ({approx}).")
        summarize_and_plot(paths[approx]["results"], paths[approx]["summary"], paths[approx]["paired"],
                           paths[approx]["plots"], statistic_names, alpha_levels, mu_grid, scan_grid)

        if os.path.isdir(qr_models_dir):
            logger.info(f"Plotting asymptotic ({approx}) vs. QR critical values (QR models: {qr_models_dir}).")
            model = model or build_model(fit_config_path, measurement, yield_scale)
            plot_cutoff_comparison(model, statistics_cfg, alpha_levels, mu_grid, tes_grid, scan_grid,
                                   qr_models_dir, paths[approx]["plots"], approx, bounds)
        else:
            logger.warning(f"No QR models at {qr_models_dir}; skipping the QR comparison figure.")
    logger.info("Asymptotic construction study completed successfully.")


if __name__ == "__main__":
    main()
