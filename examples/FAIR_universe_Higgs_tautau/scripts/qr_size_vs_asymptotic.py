"""QR training size vs. the asymptotic cutoffs, both scored against high-statistics MC (Higgs-tautau
histogram model, nominal sample size). Config: `qr_size_study`; statistics, scan grid, bounds, priors and levels come from
`train_quantile_regression`, so every statistic is exactly the one QR is trained on.

Stages (--stage, default all; each resumes):
  mc    -- n_toys toys per (mu_htautau, TES) cell of the grid, thrown and evaluated with
           train_quantile_regression._process_one_sample (same scan grid, profile bounds, and null
           snapping as the QR pool), into mc_path.
  qr    -- per training size n and replicate, QR trained on a random n-row subsample of the QR pool
           (train_quantile_regression's samples.csv; generate it with
           `train_quantile_regression.py --samples_only`), one multi-quantile model per statistic as in
           train_quantile_regression, predicted at each cell's true (mu, TES) -> predictions_path.
  plot  -- Wilks (LRS) and C_S (FTS; asymptotics.fts_cutoffs_asimov at the true parameters, on the pool's
           scan grid, nuisances bounded like the pool's scans) as fixed estimates; set-level relative MSE of every method
           against the MC quantiles (nsbi_common_utils.qr_size_study); error table and one figure per level.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import argparse
import logging
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nsbi_common_utils import asymptotics, qr_size_study
from nsbi_common_utils.quantile_regression import _select_n_jobs

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import load_config, load_statistics_config, load_scan_bounds
from train_quantile_regression import (
    _process_one_sample, _build_statistics, load_completed_samples, build_model,
)

# The QR pool's scans use the construction study's profile bounds (train_quantile_regression), so the MC
# truth and the Asimov profile do too: pool_bounds(full config).
def pool_bounds(full_config):
    return load_scan_bounds(full_config["construction_study"])

warnings.filterwarnings("ignore", category=RuntimeWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CELL_COLS = ["mu_true", "tes_true"]


def parse_args():
    parser = argparse.ArgumentParser(description="QR training size vs. asymptotic cutoffs, against MC.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--stage", choices=["mc", "tune", "qr", "plot", "all"], default="all")
    parser.add_argument("--n_jobs", type=int, default=None)
    parser.add_argument("--cv", action="store_true",
                        help="QR with hyperparameters selected per (size, statistic) by cross-validation on replicate "
                             "0's training set (config qr_size_study.cv; 'tune' stage first). Outputs get '_cv'.")
    parser.add_argument("--part", type=str, default=None,
                        help="Write this host's tune/qr rows to '<file>_part-PART' (several hosts must not append to "
                             "one CSV over NFS); every stage reads all parts.")
    parser.add_argument("--n_reps", type=int, default=None,
                        help="Override qr_size_study.n_reps in the qr stage (e.g. 1: one model per size, which with "
                             "--cv is the tuned model refitted on replicate 0's full training set).")
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="Only these training sizes in the tune/qr stages (a host's share of a split run).")
    parser.add_argument("--statistics", type=str, nargs="+", default=None,
                        help="Only these statistics in the tune/qr stages (default: all of train_quantile_regression's).")
    parser.add_argument("--threads", type=int, default=None,
                        help="CatBoost thread_count per fit (default 1); with few jobs per host, n_jobs x threads <= cores.")
    return parser.parse_args()


def cell_grid(cfg, scan_grid):
    cells = pd.DataFrame([(mu, t) for mu in cfg["mc"]["grid"]["mu_htautau"] for t in cfg["mc"]["grid"]["TES"]],
                         columns=CELL_COLS).sort_values(CELL_COLS).reset_index(drop=True)
    off = [mu for mu in cells["mu_true"].unique() if np.min(np.abs(scan_grid - mu)) > 1e-9]
    if off:
        raise ValueError(f"qr_size_study.mc.grid.mu_htautau values {off} are not scan-grid points; the statistic at "
                         f"the null would be evaluated at the nearest grid point instead.")
    return cells


def run_mc(cfg, qr_train, scan_param, scan_grid, statistics_cfg, cells, n_jobs, bounds):
    mc_path = cfg["output"]["mc_path"]
    os.makedirs(os.path.dirname(mc_path), exist_ok=True)
    n_toys = cfg["mc"]["n_toys"]
    seeds = np.random.SeedSequence([cfg["mc"]["seed"], 7]).spawn(len(cells) * n_toys)
    done = load_completed_samples(mc_path)
    fieldnames = ["sample_index", "mu_true", "tes_true"] + [f"{name}_value" for name in statistics_cfg]
    todo = [(c * n_toys + t, row.mu_true, row.tes_true) for c, row in enumerate(cells.itertuples())
            for t in range(n_toys) if c * n_toys + t not in done]
    logger.info(f"MC truth: {len(cells)} cells x {n_toys} toys; {len(todo)} to throw ({len(done)} recorded).")
    if todo:
        Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
            delayed(_process_one_sample)(
                i, float(mu), float(nu), seeds[i], qr_train["histogram_fit_config"], qr_train["measurement"],
                scan_param, scan_grid, qr_train.get("fit_strategy", 2), qr_train.get("freeze_params", []),
                statistics_cfg, mc_path, fieldnames, bounds)
            for i, mu, nu in todo)


def asymptotic_estimates(qr_train, scan_grid, statistics_cfg, alpha_levels, cells, bounds):
    """{"Wilks": {LRS: {alpha: per-cell}}, "C_S": {FTS name: {alpha: per-cell}}} at the true parameters."""
    model = build_model(qr_train["histogram_fit_config"], qr_train["measurement"])
    theta = np.tile(np.asarray(model["init_values"], dtype=float), (len(cells), 1))
    theta[:, model["idx_mu"]] = cells["mu_true"].to_numpy()
    theta[:, model["idx_tes"]] = cells["tes_true"].to_numpy()
    statistics = _build_statistics(statistics_cfg)
    alphas = [float(lvl["alpha"]) for lvl in alpha_levels]
    cs = asymptotics.fts_cutoffs_asimov(model["model"], theta, scan_grid, statistics, alphas,
                                        model["idx_mu"], bounds=bounds)
    wilks = {n: {a: cs[a][n] for a in alphas} for n, f in statistics.items() if f is None}
    c_s = {n: {a: cs[a][n] for a in alphas} for n, f in statistics.items() if f is not None}
    return {"Wilks": wilks, "C_S": c_s}


def main():
    args = parse_args()
    full = load_config(args.config)
    cfg, qr_train = full["qr_size_study"], full["train_quantile_regression"]
    ts = qr_train["test_statistics"]
    scan_grid = np.linspace(ts["scan_range"][0], ts["scan_range"][1], ts["scan_size"])
    statistics_cfg = load_statistics_config(ts)
    names = list(statistics_cfg)
    alpha_levels = qr_train["quantile_regression"]["alpha_levels"]
    n_jobs = _select_n_jobs(args.n_jobs if args.n_jobs is not None else cfg.get("n_jobs", -2))
    cells = cell_grid(cfg, scan_grid)
    out = dict(cfg["output"])
    tuning_path = os.path.join(os.path.dirname(out["predictions_path"]), "qr_tuning.csv")
    if args.cv:
        for key in ("predictions_path", "error_path", "plots_dir"):
            root, ext = os.path.splitext(out[key].rstrip("/"))
            out[key] = f"{root}_cv{ext}"
        tuning_path = tuning_path.replace(".csv", "_cv.csv")
    elif args.stage == "tune":
        raise ValueError("--stage tune needs --cv.")
    sizes = args.sizes or qr_size_study.size_grid(cfg["sizes"])
    if args.threads:
        qr_train["quantile_regression"]["algorithm_kwargs"] = {
            **(qr_train["quantile_regression"].get("algorithm_kwargs") or {}), "thread_count": args.threads}
    fit_names = names
    if args.statistics:
        unknown = sorted(set(args.statistics) - set(names))
        if unknown:
            raise ValueError(f"--statistics {unknown} are not train_quantile_regression statistics.")
        fit_names = [n for n in names if n in args.statistics]
    n_folds = int(cfg.get("cv", {}).get("n_folds", 5))

    def load_pool():
        # An optional larger pool (same prior and bounds) for the sweep only; the trained QR models keep
        # train_quantile_regression's own results_path.
        pool_path = cfg.get("pool_path", qr_train["output"]["results_path"])
        pool = pd.read_csv(pool_path).drop_duplicates("sample_index")
        logger.info(f"QR pool: {len(pool)} rows from {pool_path}")
        return pool

    if args.stage in ("mc", "all"):
        run_mc(cfg, qr_train, ts["scan_parameter"], scan_grid, statistics_cfg, cells, n_jobs, pool_bounds(full))

    pool = None
    if args.stage == "tune" or (args.cv and args.stage == "all"):
        pool = load_pool()
        qr_size_study.run_tuning(
            pool, CELL_COLS, fit_names, alpha_levels, qr_train["quantile_regression"], sizes, cfg["cv"], tuning_path,
            per_level=False, seed=cfg["seed"], n_jobs=n_jobs, logger=logger,
            write_path=qr_size_study.part_path(tuning_path, args.part))

    if args.stage in ("qr", "all"):
        pool = pool if pool is not None else load_pool()
        tuned = None
        if args.cv:
            tuned, _ = qr_size_study.best_params(qr_size_study.read_parts(tuning_path), alpha_levels, False, n_folds)
            logger.info(f"Tuned hyperparameters for {len(tuned)} (size, statistic) pairs from {tuning_path}[_part-*].")
        qr_size_study.run_qr_sweep(
            pool, CELL_COLS, fit_names, cells, alpha_levels, qr_train["quantile_regression"],
            sizes, args.n_reps or cfg["n_reps"], out["predictions_path"],
            per_level=False, seed=cfg["seed"], n_jobs=n_jobs, logger=logger, tuned=tuned,
            write_path=qr_size_study.part_path(out["predictions_path"], args.part))

    if args.stage in ("plot", "all"):
        mc = pd.read_csv(out["mc_path"]).drop_duplicates("sample_index")
        mcq = qr_size_study.mc_quantiles(mc, CELL_COLS, names, alpha_levels, cfg.get("n_boot", 200), cfg["seed"])
        if not np.allclose(mcq.drop_duplicates("cell")[CELL_COLS].to_numpy(), cells[CELL_COLS].to_numpy()):
            raise ValueError("MC cells do not match the configured grid (partial MC stage?).")
        preds = qr_size_study.read_parts(out["predictions_path"])
        if args.cv:  # the hyperparameters each (size, statistic[, level]) used, with their CV loss
            _, choice = qr_size_study.best_params(qr_size_study.read_parts(tuning_path), alpha_levels, False, n_folds)
            choice.to_csv(os.path.join(os.path.dirname(out["error_path"]), "qr_tuned_params_cv.csv"), index=False)
        fixed = asymptotic_estimates(qr_train, scan_grid, statistics_cfg, alpha_levels, cells, pool_bounds(full))
        for method, est in fixed.items():
            preds = pd.concat([preds, pd.DataFrame(qr_size_study.asymptotic_rows(method, est, alpha_levels))],
                              ignore_index=True)
        errors = qr_size_study.error_table(preds, mcq)
        summary = qr_size_study.summarize_errors(errors)
        os.makedirs(os.path.dirname(out["error_path"]), exist_ok=True)
        mcq.to_csv(os.path.join(os.path.dirname(out["error_path"]), "mc_quantiles.csv"), index=False)
        errors.to_csv(out["error_path"].replace(".csv", "_per_rep.csv"), index=False)
        summary.to_csv(out["error_path"], index=False)
        # Everything the figures draw, in one table (see qr_size_study.figure_data).
        qr_size_study.figure_data(summary, errors, mcq, "FAIR_universe_Higgs_tautau").to_csv(
            os.path.join(os.path.dirname(out["error_path"]), "qr_size_figure_data_cv.csv" if args.cv
                         else "qr_size_figure_data.csv"), index=False)
        n_mc = int(mcq["n_toys"].min())
        for lvl in alpha_levels:
            path = os.path.join(out["plots_dir"], f"qr_size_vs_asymptotic_{lvl['sigma']}sigma.pdf")
            qr_size_study.plot_error_vs_size(
                summary, names, lvl["sigma"], path,
                f"Higgs-tautau, {lvl['sigma']}$\\sigma$ critical value: {'CV-tuned QR' if args.cv else 'QR'} vs. asymptotic, "
                f"error against MC ({len(cells)} cells, {n_mc} toys each)")
            logger.info(f"Saved {path}")
        logger.info(f"Saved {out['error_path']}")


if __name__ == "__main__":
    main()
