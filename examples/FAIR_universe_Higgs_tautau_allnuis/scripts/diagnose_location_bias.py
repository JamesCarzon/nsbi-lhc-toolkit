"""Location-bias diagnostics on the construction study's toys, all nuisances varied and estimated.

The counterpart of ../FAIR_universe_Higgs_tautau/scripts/asymptotic/diagnose_location_bias.py. Cells are
location_bias.mu x every nuisance design point; toy (cell, i) uses construction_study.py's seed for
that toy, so the two are paired.

Per toy: a bounded unconditional fit (common.data_driven_start, as in construction_study.py), recording
every fitted parameter, a flag per bounded parameter for ending on its bound, and Minuit validity. Per cell (summary.csv): the mean pull (mu_hat - mu*) / s_F with
s_F = J_e^{-1/2} at the truth, its standard error and spread, the mean bias of every nuisance, the
fraction of fits on a bound, and, if the asymptotic C_S construction results exist, the 1-sigma
misses below / above and coverage of LRS and of the location_bias focus over the same toys.

Asimov closure (closure.csv): at every design point and closure_mu, the bounded fit on the Asimov
counts (should return the truth), and the focus statistic's Asimov FTS (< 0) and width s_A (flagged
within 1% of the edge of its search range).
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import logging

import numpy as np
import pandas as pd
import jax.numpy as jnp
from joblib.externals.loky import get_reusable_executor
from concurrent.futures import as_completed
from multiprocessing import Manager

from nsbi_common_utils import asymptotics
import common
from construction_study import true_points, asymptotic_path

logger = logging.getLogger(__name__)

# A fitted value within this distance of a bound counts as on the bound.
BOUND_TOL = 1e-4


def parse_args():
    parser = argparse.ArgumentParser(description="Location-bias diagnostics (pulls, nuisance bias, fits at a bound, "
                                                 "Asimov closure) on the construction study's toys.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--n_toys", type=int, default=None, help="Override location_bias.n_toys.")
    parser.add_argument("--n_jobs", type=int, default=None,
                        help="Override the config's n_jobs (an explicit value skips the memory cap).")
    parser.add_argument("--summary_only", action="store_true", help="Only redo the summary and closure.")
    return parser.parse_args()


def process_one_toy(mu, point, toy_index, rng_seed, cfg, toys_path, fieldnames):
    model = common.get_cached_model(cfg["fit_config_path"], cfg["measurement"])
    nuisances, bounds = cfg["nuisances"], common.fit_bounds(cfg["nuisances"])
    theta = common.truth_vector(model, mu, point)
    common.check_toy_fit_consistency(model, nuisances, theta, cfg["freeze_params"])
    model["model"].set_observed_data(**model["model"].throw_toy(theta, np.random.default_rng(rng_seed)))
    minuit = common.data_driven_start(model, cfg["freeze_params"], bounds, cfg["fit_strategy"])

    row = dict(zip(common.key_columns(nuisances), common.point_key(mu, point, nuisances)))
    row.update({"toy_index": toy_index, "fit_valid": bool(minuit.valid)})
    for name, value in zip(model["list_params"], minuit.values):
        row[f"{name}_hat"] = float(value)
        if name in bounds:
            lo, hi = bounds[name]
            row[f"{name}_at_bound"] = bool(value <= lo + BOUND_TOL or value >= hi - BOUND_TOL)
    common.append_result_row(toys_path, row, fieldnames)


def _select(df, keys, key):
    mask = np.ones(len(df), dtype=bool)
    for col, value in zip(keys, key):
        mask &= np.isclose(df[col], value)
    return df[mask]


def summarize(model, nuisances, cells, toys_path, construction_path, statistic_names, n_toys):
    keys = common.key_columns(nuisances)
    df = pd.read_csv(toys_path)
    df = df[df["toy_index"] < n_toys]
    construction = None
    if os.path.exists(construction_path):
        construction = pd.read_csv(construction_path)
        construction = construction[construction["toy_index"] < n_toys]
    else:
        logger.warning(f"No construction results at {construction_path}; the summary has no miss split.")
    thetas = np.array([common.truth_vector(model, mu, point) for mu, point in cells])
    s_F = np.exp(-0.5 * np.log(asymptotics.effective_information(
        asymptotics.expected_information(model["model"], thetas), model["idx_mu"])))

    rows = []
    for (mu, point), theta, s in zip(cells, thetas, s_F):
        key = common.point_key(mu, point, nuisances)
        sel = _select(df, keys, key)
        pull = (sel[f"{common.POI}_hat"] - mu) / s
        row = {**dict(zip(keys, key)), "n_toys": len(sel), "s_F": s, "pull_mean": pull.mean(),
               "pull_se": pull.std() / np.sqrt(len(sel)), "pull_std": pull.std(), "fit_valid": sel["fit_valid"].mean()}
        for name in nuisances:
            row[f"{name}_bias"] = (sel[f"{name}_hat"] - theta[model["idx"][name]]).mean()
            row[f"{name}_at_bound"] = sel[f"{name}_at_bound"].mean()
        if construction is not None:
            c = _select(construction, keys, key)
            for name in statistic_names:
                p = f"{name}_1sigma"
                row.update({f"{p}_miss_below": (c[f"{p}_upper"] < mu).mean(),
                            f"{p}_miss_above": (c[f"{p}_lower"] > mu).mean(),
                            f"{p}_coverage": c[f"{p}_covered"].mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def asimov_closure(model, nuisances, design, closure_mu, scan_grid, focus_name, focus, alpha, freeze_params,
                   fit_strategy):
    bounds = common.fit_bounds(nuisances)
    cells = [(mu, point) for point in design for mu in closure_mu]
    thetas = np.array([common.truth_vector(model, mu, point) for mu, point in cells])
    _, details, extra = asymptotics.fts_cutoffs_asimov(model["model"], thetas, scan_grid, {focus_name: focus}, [alpha],
                                                       model["idx_mu"], bounds=bounds, return_details=True)
    s_A, lam_fA, s_F = details[focus_name]["s_A"], details[focus_name]["lam_fA"], extra["s_F"]
    rows = []
    for i, ((mu, point), theta) in enumerate(zip(cells, thetas)):
        model["model"].set_observed_data(expected_hist=model["model"]._get_expected_hist(jnp.asarray(theta)))
        minuit = common.data_driven_start(model, freeze_params, bounds, fit_strategy)
        errors = {f"{name}_hat_minus_true": float(v) - t for name, v, t in zip(model["list_params"], minuit.values, theta)}
        rows.append({**dict(zip(common.key_columns(nuisances), common.point_key(mu, point, nuisances))),
                     "fit_valid": bool(minuit.valid), **errors,
                     "max_abs_closure_error": max(abs(v) for v in errors.values()),
                     "lam_fA": lam_fA[i], "lam_fA_negative": bool(lam_fA[i] < 0), "s_A": s_A[i], "s_F": s_F[i],
                     "s_A_at_edge": bool(s_A[i] < 1.01 * s_F[i] / 50.0 or s_A[i] > 0.99 * s_F[i] * 50.0)})
    return pd.DataFrame(rows)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    args = parse_args()
    full_config = common.load_config(args.config)
    config_workflow = full_config["construction_study"]
    diag_cfg = config_workflow["location_bias"]
    nuisances = common.load_nuisances(config_workflow)
    n_toys_grid = config_workflow["n_toys"]
    n_toys = args.n_toys if args.n_toys is not None else diag_cfg["n_toys"]
    if n_toys > n_toys_grid:
        raise ValueError(f"n_toys={n_toys} exceeds construction_study.n_toys={n_toys_grid}; toys would not be paired.")
    cfg = {"fit_config_path": config_workflow["histogram_fit_config"], "measurement": config_workflow["measurement"],
           "fit_strategy": config_workflow.get("fit_strategy", 2),
           "freeze_params": config_workflow.get("freeze_params", []), "nuisances": nuisances}

    points = true_points(config_workflow, nuisances)
    diag_mu = [float(mu) for mu in diag_cfg["mu"]]
    cells = [(p, mu, point) for p, (mu, point) in enumerate(points) if any(np.isclose(mu, diag_mu))]
    design = common.nuisance_design(nuisances, config_workflow["grid"].get("design", {}))

    out_dir = diag_cfg["output_dir"]
    toys_path, summary_path, closure_path = (os.path.join(out_dir, f) for f in ("toys.csv", "summary.csv", "closure.csv"))
    ts_config = config_workflow["test_statistics"]
    scan_grid = np.linspace(ts_config["scan_range"][0], ts_config["scan_range"][1], ts_config["scan_size"])
    statistics = common.build_statistics(common.load_statistics_config(ts_config))
    focus_name = diag_cfg["focus"]
    alpha = next(lvl["alpha"] for lvl in full_config["alpha_levels"] if lvl["sigma"] == 1)

    model = common.build_model(cfg["fit_config_path"], cfg["measurement"])
    fieldnames = (common.key_columns(nuisances) + ["toy_index", "fit_valid"]
                  + [f"{p}_hat" for p in model["list_params"]] + [f"{p}_at_bound" for p in nuisances])

    if not args.summary_only:
        child_seeds = np.random.SeedSequence(config_workflow["seed"]).spawn(len(points) * n_toys_grid)
        completed = common.load_completed(toys_path, nuisances)
        tasks = [(mu, point, i, child_seeds[p * n_toys_grid + i]) for p, mu, point in cells for i in range(n_toys)
                 if common.point_key(mu, point, nuisances) + (i,) not in completed]
        logger.info(f"{len(cells)} cells x {n_toys} toys; {len(tasks)} to fit")
        if tasks:
            n_jobs = common.select_n_jobs(args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2),
                                          explicit=args.n_jobs is not None)
            with Manager() as manager:
                executor = get_reusable_executor(max_workers=n_jobs, initializer=common.init_worker,
                                                 initargs=(manager.Semaphore(common.MAX_CONCURRENT_BUILDS),), reuse=True)
                futures = [executor.submit(process_one_toy, mu, point, i, seed, cfg, toys_path, fieldnames)
                           for mu, point, i, seed in tasks]
                for n_done, future in enumerate(as_completed(futures), 1):
                    future.result()
                    if n_done % 200 == 0 or n_done == len(futures):
                        logger.info(f"Completed {n_done}/{len(futures)} fits")

    construction_path = asymptotic_path(config_workflow["output"]["results_path"], "asimov")
    summary = summarize(model, nuisances, [(mu, point) for _, mu, point in cells], toys_path, construction_path,
                        ["LRS", focus_name], n_toys)
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}\n{summary.to_string(index=False, float_format='%.3f')}")

    closure = asimov_closure(model, nuisances, design, diag_cfg["closure_mu"], scan_grid, focus_name,
                             statistics[focus_name], alpha, cfg["freeze_params"], cfg["fit_strategy"])
    closure.to_csv(closure_path, index=False)
    logger.info(f"Saved Asimov closure: {closure_path}\n{closure.to_string(index=False, float_format='%.4f')}")


if __name__ == "__main__":
    main()
