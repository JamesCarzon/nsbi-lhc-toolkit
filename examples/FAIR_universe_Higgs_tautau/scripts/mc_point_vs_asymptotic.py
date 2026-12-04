"""Plain MC vs. the asymptotic cutoffs at one parameter point: how many toys at (mu_htautau, nominal TES) does the
empirical quantile need before it beats Wilks (LRS) / C_S (FTS)? Config: `mc_point_study`; statistics,
scan grid, bounds and levels from `train_quantile_regression`. Logic in nsbi_common_utils.mc_point_study.

Stages (--stage):
  mc    -- this host's share of the toys at the point (--n_toys, --seed, --part), thrown and evaluated
           exactly as the QR-size MC truth (qr_size_vs_asymptotic.run_mc: same scan grid, profile bounds, null
           snapping) into <mc_dir>/mc_point_<part>.csv. Resumes. Give every host its own --seed and --part.
  plot  -- all parts: plain-MC relative MSE vs. toys (subsample against left-out reference), the asymptotic
           cutoff's squared bias, the crossover m*; tables in mc_dir, figure in plots_dir.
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

from nsbi_common_utils import mc_point_study
from nsbi_common_utils.quantile_regression import _select_n_jobs

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import load_config, load_statistics_config
from qr_size_vs_asymptotic import CELL_COLS, run_mc, asymptotic_estimates, pool_bounds

warnings.filterwarnings("ignore", category=RuntimeWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Plain MC vs. asymptotic cutoffs at one parameter point.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--stage", choices=["mc", "plot"], required=True)
    parser.add_argument("--n_toys", type=int, default=None, help="mc: this part's number of toys.")
    parser.add_argument("--seed", type=int, default=None, help="mc: this part's seed (distinct per part).")
    parser.add_argument("--part", type=str, default=None, help="mc: part tag -> mc_point_<part>.csv.")
    parser.add_argument("--n_jobs", type=int, default=-2)
    return parser.parse_args()


def nominal_tes(qr_train):
    """TES 'Nominal' of the histogram fit config's systematics."""
    import yaml
    with open(qr_train["histogram_fit_config"]) as f:
        fit = yaml.safe_load(f)
    for block in fit.values():
        if isinstance(block, list):
            for entry in block:
                if isinstance(entry, dict) and entry.get("Name") == "TES" and "Nominal" in entry:
                    return float(entry["Nominal"])
    raise ValueError(f"No TES Nominal in {qr_train['histogram_fit_config']}.")


def point_cell(cfg, qr_train, scan_grid):
    """One-row cells frame at (mu_htautau, TES); TES 'nominal' = the fit config's TES Nominal."""
    tes = nominal_tes(qr_train) if cfg["point"].get("nuisance", "nominal") == "nominal" else float(cfg["point"]["nuisance"])
    mu = float(cfg["point"]["mu"])
    if np.min(np.abs(scan_grid - mu)) > 1e-9:
        raise ValueError(f"mc_point_study.point.mu = {mu} is not a scan-grid point.")
    return pd.DataFrame([(mu, tes)], columns=CELL_COLS)


def main():
    args = parse_args()
    full = load_config(args.config)
    cfg, qr_train = full["mc_point_study"], full["train_quantile_regression"]
    ts = qr_train["test_statistics"]
    scan_grid = np.linspace(ts["scan_range"][0], ts["scan_range"][1], ts["scan_size"])
    statistics_cfg = load_statistics_config(ts)
    alpha_levels = qr_train["quantile_regression"]["alpha_levels"]
    cell = point_cell(cfg, qr_train, scan_grid)
    label = f"mu = {cell.mu_true[0]:g}, TES = {cell.tes_true[0]:g} (nominal)" \
        if cfg["point"].get("nuisance", "nominal") == "nominal" else f"mu = {cell.mu_true[0]:g}, TES = {cell.tes_true[0]:g}"
    logger.info(f"Point: {label}")
    if args.stage == "mc":
        if args.n_toys is None or args.seed is None or not args.part:
            raise ValueError("--stage mc needs --n_toys, --seed and --part.")
        part_cfg = {"mc": {"n_toys": args.n_toys, "seed": args.seed},
                    "output": {"mc_path": os.path.join(cfg["output"]["mc_dir"], f"mc_point_{args.part}.csv")}}
        run_mc(part_cfg, qr_train, ts["scan_parameter"], scan_grid, statistics_cfg, cell, _select_n_jobs(args.n_jobs),
               pool_bounds(full))
        return
    mc = mc_point_study.load_parts(cfg["output"]["mc_dir"], CELL_COLS, dict(zip(CELL_COLS, cell.iloc[0])))
    asym = asymptotic_estimates(qr_train, scan_grid, statistics_cfg, alpha_levels, cell, pool_bounds(full))
    mc_point_study.run_plot(cfg, mc, list(statistics_cfg), alpha_levels, asym, label, "Higgs-tautau", logger)


if __name__ == "__main__":
    main()
