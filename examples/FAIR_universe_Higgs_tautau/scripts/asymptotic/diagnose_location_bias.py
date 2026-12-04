"""Location-bias diagnostics for the construction study (histogram model only).

A shift of mu_hat by a fraction of a standard error leaves the (symmetric) LRS coverage nearly
unchanged but costs the gFTS coverage at first order far from the focus, where its acceptance region
is effectively one-sided. This script measures that shift directly, on the construction study's own
toys: the toy seeds are assigned exactly as in perform_construction_study.py (one child of
SeedSequence(seed) per (grid point, toy) over the full configured grid and n_toys), so toy
(mu, TES, i) here is toy (mu, TES, i) of the construction-study CSVs.

Per toy (--cells, --n_toys; a spot check, not part of the pipeline): an unconditional fit with the
profile bounds (config scan_bounds, or --scan_bounds), recording every fitted parameter, whether a
bounded parameter ended on its bound, and Minuit's validity flag.

Per cell, written to summary{suffix}.csv:
  - pull_mean, pull_se, pull_std: (mu_hat - mu*) / s_F, with s_F = J_e^{-1/2} at the truth;
  - <param>_bias: mean(param_hat - param*) for every fitted nuisance parameter;
  - <param>_at_bound: fraction of fits ending on a bound of <param>;
  - if the matching asymptotic C_S construction CSV exists (same bounds suffix), the 1-sigma
    miss_below / miss_above / coverage of LRS and of the --focus statistic, over the same toys.

Asimov closure, written to closure{suffix}.csv: for every TES* of the cells and every mu0 in
closure_mu, the bounded unconditional fit on the Asimov counts lam(theta0) (should return theta0),
and the Asimov FTS lam_fA (should be < 0) and Asimov width s_A of the focus statistic (flagged when it
is within 1% of the edge of its search range [s_F/50, 50 s_F]).
"""

import os

# Same CPU/threading setup as perform_construction_study.py. Must be set before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import io
import argparse
import contextlib
import logging

import numpy as np
import pandas as pd
import jax.numpy as jnp
from joblib.externals.loky import get_reusable_executor
from concurrent.futures import as_completed
from multiprocessing import Manager

from nsbi_common_utils import asymptotics
from nsbi_common_utils.quantile_regression import _select_n_jobs
import sys
_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import build_model, load_config, append_result_row, load_statistics_config, insert_suffix, \
    check_toy_fit_consistency
from train_quantile_regression import _cap_n_jobs_by_memory, _build_statistics
from perform_construction_study import (
    _MAX_CONCURRENT_BUILDS, _init_worker, load_completed, load_scan_bounds, scan_bounds_suffix,
)
from construction_study import _get_cached_model, asymptotic_path

logger = logging.getLogger(__name__)

# A fitted value within this distance of a bound counts as on the bound.
BOUND_TOL = 1e-4


def parse_args():
    parser = argparse.ArgumentParser(description="Location-bias diagnostics (mean pull, nuisance bias, fits at a "
                                                 "bound, Asimov closure) on the construction study's toys.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--cells", nargs="+", required=True, metavar="MU,TES",
                        help="(mu_true, TES_true) construction_study grid points to diagnose, e.g. 0.6,-0.9 1.5,0.9.")
    parser.add_argument("--n_toys", type=int, default=500,
                        help="First n_toys of each cell's (paired) construction-study toys.")
    parser.add_argument("--focus", type=str, default="FTS_std0.25_dfinf",
                        help="Statistic whose miss split and Asimov width s_A are reported.")
    parser.add_argument("--closure_mu", type=float, nargs="+", default=[0.0, 0.6, 1.5, 3.0],
                        help="mu0 values of the Asimov closure check (at every TES of the cells).")
    parser.add_argument("--output_dir", type=str, default="./output/location_bias")
    parser.add_argument("--n_jobs", type=int, default=None,
                        help="Override the config's n_jobs (an explicit value skips the memory cap).")
    parser.add_argument("--scan_bounds", nargs="+", default=None, metavar="NAME=LO,HI",
                        help="Override the config's scan_bounds per parameter (e.g. TES=-2,2); outputs get a suffix.")
    parser.add_argument("--summary_only", action="store_true", help="Only redo the summary and closure.")
    return parser.parse_args()


def _quiet_fit(inference, fit_strategy, freeze_params, bounds):
    """inference.perform_fit without its printed Minuit summary; returns the Minuit object."""
    with contextlib.redirect_stdout(io.StringIO()):
        inference.perform_fit(fit_strategy=fit_strategy, freeze_params=freeze_params, bounds=bounds)
    return inference.last_minuit


def _fit_row(model, minuit, bounds):
    """{<param>_hat, <param>_at_bound (bounded params), fit_valid} from a fitted Minuit object."""
    row = {"fit_valid": bool(minuit.valid)}
    for name, value in zip(model["list_params"], minuit.values):
        row[f"{name}_hat"] = float(value)
        if name in bounds:
            lo, hi = bounds[name]
            row[f"{name}_at_bound"] = bool(value <= lo + BOUND_TOL or value >= hi - BOUND_TOL)
    return row


def _process_one_toy(mu_true, tes_true, toy_index, rng_seed, fit_config_path, measurement, fit_strategy,
                     freeze_params, bounds, results_path, fieldnames):
    model = _get_cached_model(fit_config_path, measurement)
    true_param_vec = np.array(model["init_values"], dtype=float, copy=True)
    true_param_vec[model["idx_mu"]] = mu_true
    true_param_vec[model["idx_tes"]] = tes_true
    check_toy_fit_consistency(model, true_param_vec, freeze_params, bounds)

    rng = np.random.default_rng(rng_seed)
    model["model"].set_observed_data(**model["model"].throw_toy(true_param_vec, rng))
    minuit = _quiet_fit(model["inference"], fit_strategy, freeze_params, bounds)
    row = {"mu_true": mu_true, "tes_true": tes_true, "toy_index": toy_index, **_fit_row(model, minuit, bounds)}
    append_result_row(results_path, row, fieldnames)


def _truth(model, mu, tes):
    theta = np.array(model["init_values"], dtype=float, copy=True)
    theta[model["idx_mu"]] = mu
    theta[model["idx_tes"]] = tes
    return theta


def summarize(model, toys_path, cells, bounds, construction_path, statistic_names, n_toys):
    df = pd.read_csv(toys_path)
    df = df[df["toy_index"] < n_toys]
    params = model["list_params"]
    nuisances = [p for p in params if p != params[model["idx_mu"]]]
    truths = np.array([_truth(model, mu, tes) for mu, tes in cells])
    s_F = np.exp(-0.5 * np.log(asymptotics.effective_information(
        asymptotics.expected_information(model["model"], truths), model["idx_mu"])))

    construction = None
    if os.path.exists(construction_path):
        construction = pd.read_csv(construction_path)
        construction = construction[construction["toy_index"] < n_toys]
    else:
        logger.warning(f"No construction results at {construction_path}; the summary has no miss split.")

    rows = []
    for (mu, tes), theta, s in zip(cells, truths, s_F):
        sel = df[np.isclose(df["mu_true"], mu) & np.isclose(df["tes_true"], tes)]
        pull = (sel[f"{params[model['idx_mu']]}_hat"] - mu) / s
        row = {"mu_true": mu, "tes_true": tes, "n_toys": len(sel), "s_F": s,
               "pull_mean": pull.mean(), "pull_se": pull.std() / np.sqrt(len(sel)), "pull_std": pull.std(),
               "fit_valid": sel["fit_valid"].mean()}
        for i, name in enumerate(params):
            if name in nuisances:
                row[f"{name}_bias"] = (sel[f"{name}_hat"] - theta[i]).mean()
            if f"{name}_at_bound" in sel:
                row[f"{name}_at_bound"] = sel[f"{name}_at_bound"].mean()
        if construction is not None:
            c = construction[np.isclose(construction["mu_true"], mu) & np.isclose(construction["tes_true"], tes)]
            for name in statistic_names:
                prefix = f"{name}_1sigma"
                row[f"{prefix}_n"] = len(c)
                row[f"{prefix}_miss_below"] = (c[f"{prefix}_upper"] < mu).mean()
                row[f"{prefix}_miss_above"] = (c[f"{prefix}_lower"] > mu).mean()
                row[f"{prefix}_coverage"] = c[f"{prefix}_covered"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def asimov_closure(model, tes_values, closure_mu, bounds, scan_grid, focus_name, focus, alpha, fit_strategy,
                   freeze_params):
    """Bounded unconditional fit on the Asimov counts at each theta0 = (mu0, TES*, others nominal), and
    the focus statistic's Asimov FTS / width at theta0."""
    thetas = np.array([_truth(model, mu, tes) for tes in tes_values for mu in closure_mu])
    _, details, extra = asymptotics.fts_cutoffs_asimov(model["model"], thetas, scan_grid, {focus_name: focus},
                                                       [alpha], model["idx_mu"], bounds=bounds, return_details=True)
    s_A, lam_fA, s_F = details[focus_name]["s_A"], details[focus_name]["lam_fA"], extra["s_F"]
    rows = []
    for i, theta in enumerate(thetas):
        model["model"].set_observed_data(expected_hist=model["model"]._get_expected_hist(jnp.asarray(theta)))
        minuit = _quiet_fit(model["inference"], fit_strategy, freeze_params, bounds)
        row = {"mu0": theta[model["idx_mu"]], "tes_true": theta[model["idx_tes"]], "fit_valid": bool(minuit.valid)}
        for name, value, true_value in zip(model["list_params"], minuit.values, theta):
            row[f"{name}_hat_minus_true"] = float(value) - true_value
        row["max_abs_closure_error"] = max(abs(row[f"{name}_hat_minus_true"]) for name in model["list_params"])
        row.update({"lam_fA": lam_fA[i], "lam_fA_negative": bool(lam_fA[i] < 0), "s_A": s_A[i], "s_F": s_F[i],
                    "s_A_at_edge": bool(s_A[i] < 1.01 * s_F[i] / 50.0 or s_A[i] > 0.99 * s_F[i] * 50.0)})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    args = parse_args()
    full_config = load_config(args.config)
    config_workflow = full_config["construction_study"]

    seed = config_workflow["seed"]
    n_toys_grid = config_workflow["n_toys"]  # the seed assignment uses the construction study's full n_toys
    n_toys = args.n_toys
    if n_toys > n_toys_grid:
        raise ValueError(f"n_toys={n_toys} exceeds construction_study.n_toys={n_toys_grid}; toys would not be paired.")
    fit_strategy = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    measurement = config_workflow["measurement"]
    fit_config_path = config_workflow["histogram_fit_config"]
    grid_points = [(mu, tes) for mu in config_workflow["grid"]["mu_htautau"] for tes in config_workflow["grid"]["TES"]]
    cells = [tuple(float(v) for v in cell.split(",")) for cell in args.cells]
    for cell in cells:
        if cell not in grid_points:
            raise ValueError(f"Cell {cell} is not a construction_study grid point; its toys would not be paired.")

    bounds = load_scan_bounds(config_workflow, args.scan_bounds)
    suffix = scan_bounds_suffix(config_workflow, bounds)
    logger.info(f"Profile bounds: {bounds}" + (f" (outputs suffixed {suffix})" if suffix else ""))
    out_dir = args.output_dir
    toys_path = os.path.join(out_dir, f"toys{suffix}.csv")
    summary_path = os.path.join(out_dir, f"summary{suffix}.csv")
    closure_path = os.path.join(out_dir, f"closure{suffix}.csv")

    ts_config = config_workflow["test_statistics"]
    scan_grid = np.linspace(ts_config["scan_range"][0], ts_config["scan_range"][1], ts_config["scan_size"])
    statistics = _build_statistics(load_statistics_config(ts_config))
    focus_name = args.focus
    alpha = next(lvl["alpha"] for lvl in full_config["train_quantile_regression"]["quantile_regression"]["alpha_levels"]
                 if lvl["sigma"] == 1)

    model = build_model(fit_config_path, measurement)
    fieldnames = (["mu_true", "tes_true", "toy_index", "fit_valid"] + [f"{p}_hat" for p in model["list_params"]]
                  + [f"{p}_at_bound" for p in model["list_params"] if p in bounds])

    if not args.summary_only:
        child_seeds = np.random.SeedSequence(seed).spawn(len(grid_points) * n_toys_grid)
        completed = load_completed(toys_path)
        tasks = [(mu, tes, i, child_seeds[grid_points.index((mu, tes)) * n_toys_grid + i])
                 for mu, tes in cells for i in range(n_toys) if (mu, tes, i) not in completed]
        logger.info(f"{len(cells)} cells x {n_toys} toys; {len(tasks)} to fit (already recorded: {len(completed)})")
        if tasks:
            n_jobs_config = args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2)
            n_jobs = (_select_n_jobs(n_jobs_config) if args.n_jobs is not None
                      else _cap_n_jobs_by_memory(_select_n_jobs(n_jobs_config)))
            with Manager() as manager:
                executor = get_reusable_executor(max_workers=n_jobs, initializer=_init_worker,
                                                 initargs=(manager.Semaphore(_MAX_CONCURRENT_BUILDS),), reuse=True)
                futures = [executor.submit(_process_one_toy, mu, tes, i, rng_seed, fit_config_path, measurement,
                                           fit_strategy, freeze_params, bounds, toys_path, fieldnames)
                           for mu, tes, i, rng_seed in tasks]
                for n_done, future in enumerate(as_completed(futures), 1):
                    future.result()
                    if n_done % 100 == 0 or n_done == len(futures):
                        logger.info(f"Completed {n_done}/{len(futures)} fits")

    construction_path = insert_suffix(asymptotic_path(config_workflow["output"]["results_path"], 1.0, "asimov"), suffix)
    summary = summarize(model, toys_path, cells, bounds, construction_path, ["LRS", focus_name], n_toys)
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}\n{summary.to_string(index=False, float_format='%.3f')}")

    closure = asimov_closure(model, sorted({tes for _, tes in cells}), args.closure_mu, bounds, scan_grid,
                             focus_name, statistics[focus_name], alpha, fit_strategy, freeze_params)
    closure.to_csv(closure_path, index=False)
    logger.info(f"Saved Asimov closure: {closure_path}\n{closure.to_string(index=False, float_format='%.4f')}")


if __name__ == "__main__":
    main()
