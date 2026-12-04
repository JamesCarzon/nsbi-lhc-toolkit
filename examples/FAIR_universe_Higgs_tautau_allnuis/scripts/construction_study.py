"""Construction (coverage) study with asymptotic critical values, all nuisances varied and estimated.

The counterpart of ../FAIR_universe_Higgs_tautau/scripts/asymptotic/construction_study.py: for every
true point (mu_htautau from grid.mu_htautau, crossed with the nuisance design of common.nuisance_design),
throw n_toys toys, scan every configured statistic over mu_htautau (profiling every nuisance within its
bounds), and build one interval per (statistic, level) from the critical values (see
nsbi_common_utils.asymptotics):

  - LRS: Wilks;
  - FTS: "wide" (C_A), "product" (C_B, Gaussian product) and/or "asimov" (C_S, Asimov width, with the
    Asimov profile bounded like the observed one). Several can be given: each toy is scanned once and
    each approximation is written to its own "_asymptotic[_{approximation}]" outputs.

Toy seeds: one child of SeedSequence(seed) per (true point, toy), in grid order (mu outer, design
point inner), so diagnose_location_bias.py throws the same toys.
"""

import os

# Force CPU and single-threaded math per worker (see ../FAIR_universe_Higgs_tautau). Before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import logging
import warnings

import numpy as np
from joblib.externals.loky import get_reusable_executor
from concurrent.futures import as_completed
from multiprocessing import Manager

from nsbi_common_utils import asymptotics
import common

warnings.filterwarnings("ignore", category=RuntimeWarning)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Asymptotic construction study with every nuisance varied in the "
                                                 "toys and profiled in the fits.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--n_toys", type=int, default=None, help="Override the config's n_toys.")
    parser.add_argument("--n_jobs", type=int, default=None,
                        help="Override the config's n_jobs (an explicit value skips the memory cap).")
    parser.add_argument("--approximation", choices=["wide", "product", "asimov"], nargs="+", default=["asimov"],
                        help="FTS cutoff(s): Asimov-width C_S (default), wide-focus C_A and/or Gaussian-product C_B.")
    parser.add_argument("--plot_only", action="store_true", help="Only redo the summaries and plots.")
    return parser.parse_args()


def asymptotic_path(path, approximation):
    """Output path with "_asymptotic" ("_asymptotic_{approximation}" unless "wide") inserted."""
    return common.insert_suffix(path, "_asymptotic" if approximation == "wide" else f"_asymptotic_{approximation}")


def true_points(config_workflow, nuisances):
    """[(mu, {nuisance: value})] in seed order: mu outer, nuisance design point inner."""
    design = common.nuisance_design(nuisances, config_workflow["grid"].get("design", {}))
    return [(float(mu), point) for mu in config_workflow["grid"]["mu_htautau"] for point in design]


_focus_moments_cache = {}


def focus_moments(focus):
    """asymptotics.focus_moments, cached per focus configuration (needed for every toy)."""
    key = tuple(sorted(focus.kwds.items()))
    if key not in _focus_moments_cache:
        _focus_moments_cache[key] = asymptotics.focus_moments(focus)
    return _focus_moments_cache[key]


def critical_values(model, theta_hat, scan_grid, statistics, alpha_levels, approximation, bounds):
    """{sigma: {name: critical value at every scan point}}; theta_hat (n_scan, P) is the restricted MLE."""
    alphas = [lvl["alpha"] for lvl in alpha_levels]
    if approximation == "asimov":
        crit = asymptotics.fts_cutoffs_asimov(model["model"], theta_hat, scan_grid, statistics, alphas,
                                              model["idx_mu"], bounds=bounds)
        return {lvl["sigma"]: crit[float(lvl["alpha"])] for lvl in alpha_levels}
    log_je = np.log(asymptotics.effective_information(
        asymptotics.expected_information(model["model"], theta_hat), model["idx_mu"]))
    out = {}
    for lvl in alpha_levels:
        out[lvl["sigma"]] = {}
        for name, focus in statistics.items():
            if focus is None:
                out[lvl["sigma"]][name] = np.full(len(scan_grid), asymptotics.wilks_cutoff(lvl["alpha"]))
            elif approximation == "wide":
                out[lvl["sigma"]][name] = asymptotics.fts_cutoff(lvl["alpha"], log_je, focus.logpdf(scan_grid))
            else:
                out[lvl["sigma"]][name] = asymptotics.fts_cutoff_gaussian_product(
                    lvl["alpha"], log_je, scan_grid, *focus_moments(focus))
    return out


def process_one_toy(mu_true, point, toy_index, rng_seed, cfg, results_paths, fieldnames):
    """Throw one toy at (mu_true, point), scan every statistic once, and append one row per
    approximation still missing this toy ({approximation: results_path})."""
    model = common.get_cached_model(cfg["fit_config_path"], cfg["measurement"])
    statistics = common.build_statistics(cfg["statistics_cfg"])
    nuisances, bounds = cfg["nuisances"], common.fit_bounds(cfg["nuisances"])

    true_param_vec = common.truth_vector(model, mu_true, point)
    common.check_toy_fit_consistency(model, nuisances, true_param_vec, cfg["freeze_params"])
    rng = np.random.default_rng(rng_seed)
    model["model"].set_observed_data(**model["model"].throw_toy(true_param_vec, rng))
    common.data_driven_start(model, cfg["freeze_params"], bounds, cfg["fit_strategy"])  # seeds every scan point

    scan_points, stat_values, rmle = model["inference"].perform_multi_profile_scan(
        parameter_name=common.POI, grid=cfg["scan_grid"], fit_strategy=cfg["fit_strategy"],
        freeze_params=cfg["freeze_params"], statistics=statistics, return_rmle=True, bounds=bounds)
    theta_hat = np.column_stack([rmle[name] for name in model["list_params"]])

    key = dict(zip(common.key_columns(nuisances), common.point_key(mu_true, point, nuisances)))
    for approximation, results_path in results_paths.items():
        crit = critical_values(model, theta_hat, cfg["scan_grid"], statistics, cfg["alpha_levels"],
                               approximation, bounds)
        row = {**key, "toy_index": toy_index}
        for lvl in cfg["alpha_levels"]:
            for name in statistics:
                lo, hi, length, covered = common.construct_ci(scan_points, stat_values[name],
                                                              crit[lvl["sigma"]][name], mu_true)
                prefix = f"{name}_{lvl['sigma']}sigma"
                row.update({f"{prefix}_lower": lo, f"{prefix}_upper": hi,
                            f"{prefix}_length": length, f"{prefix}_covered": covered})
        common.append_result_row(results_path, row, fieldnames)
    common.periodic_gc()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    args = parse_args()
    full_config = common.load_config(args.config)
    config_workflow = full_config["construction_study"]
    nuisances = common.load_nuisances(config_workflow)
    ts_config = config_workflow["test_statistics"]
    if ts_config["scan_parameter"] != common.POI:
        raise ValueError(f"scan_parameter must be {common.POI}.")
    statistics_cfg = common.load_statistics_config(ts_config)
    cfg = {
        "fit_config_path": config_workflow["histogram_fit_config"],
        "measurement": config_workflow["measurement"],
        "fit_strategy": config_workflow.get("fit_strategy", 2),
        "freeze_params": config_workflow.get("freeze_params", []),
        "nuisances": nuisances,
        "statistics_cfg": statistics_cfg,
        "scan_grid": np.linspace(ts_config["scan_range"][0], ts_config["scan_range"][1], ts_config["scan_size"]),
        "alpha_levels": full_config["alpha_levels"],
    }
    n_toys = args.n_toys if args.n_toys is not None else config_workflow["n_toys"]
    points = true_points(config_workflow, nuisances)
    logger.info(f"{len(points) // len(config_workflow['grid']['mu_htautau'])} nuisance design points x "
                f"{len(config_workflow['grid']['mu_htautau'])} mu values; profile bounds {common.fit_bounds(nuisances)}")

    output = config_workflow["output"]
    approximations = list(dict.fromkeys(args.approximation))
    paths = {a: {k: asymptotic_path(output[k], a) for k in ("results_path", "summary_path", "paired_summary_path",
                                                             "plots_dir")} for a in approximations}

    if not args.plot_only:
        child_seeds = np.random.SeedSequence(config_workflow["seed"]).spawn(len(points) * config_workflow["n_toys"])
        if n_toys > config_workflow["n_toys"]:
            raise ValueError("--n_toys may not exceed the config's n_toys (the seeds are assigned over the latter).")
        completed = {a: common.load_completed(paths[a]["results_path"], nuisances) for a in approximations}
        fieldnames = common.key_columns(nuisances) + ["toy_index"] + common.interval_fieldnames(
            statistics_cfg, cfg["alpha_levels"])
        tasks = []
        for p, (mu, point) in enumerate(points):
            for toy_index in range(n_toys):
                key = common.point_key(mu, point, nuisances) + (toy_index,)
                missing = {a: paths[a]["results_path"] for a in approximations if key not in completed[a]}
                if missing:
                    tasks.append((mu, point, toy_index, child_seeds[p * config_workflow["n_toys"] + toy_index], missing))
        logger.info(f"{len(points)} true points x {n_toys} toys; {len(tasks)} to process")

        if tasks:
            n_jobs = common.select_n_jobs(args.n_jobs if args.n_jobs is not None else config_workflow.get("n_jobs", -2),
                                          explicit=args.n_jobs is not None)
            with Manager() as manager:
                executor = get_reusable_executor(max_workers=n_jobs, initializer=common.init_worker,
                                                 initargs=(manager.Semaphore(common.MAX_CONCURRENT_BUILDS),), reuse=True)
                futures = [executor.submit(process_one_toy, mu, point, toy_index, seed, cfg, missing, fieldnames)
                           for mu, point, toy_index, seed, missing in tasks]
                for n_done, future in enumerate(as_completed(futures), 1):
                    future.result()
                    if n_done % 100 == 0 or n_done == len(futures):
                        logger.info(f"Completed {n_done}/{len(futures)} toys")

    for a in approximations:
        common.summarize_and_plot(paths[a]["results_path"], paths[a]["summary_path"], paths[a]["paired_summary_path"],
                                  paths[a]["plots_dir"], list(statistics_cfg), cfg["alpha_levels"], nuisances,
                                  cfg["scan_grid"])
    logger.info("Asymptotic construction study completed.")


if __name__ == "__main__":
    main()
