"""IQN training size vs. the asymptotic cutoffs, both scored against high-statistics MC: the implicit
quantile network counterpart of qr_size_vs_asymptotic.py (CatBoost), on the same QR pool subsamples
(qr_size_study.seed), MC cells and MC truth. Config: `iqn_size_study` (model, tuning, ablation arms,
outputs), with sizes, replicates, pool and MC truth from `qr_size_study`; statistics and levels from
`train_quantile_regression`. Logic in nsbi_common_utils.iqn_size_study.

Stages (--stage, default all; each resumes):
  tune  -- per (size, statistic) -- and per size for the shared network -- random search over
           iqn_size_study.cv.params on replicate 0's training set, early stopping on held-out pinball loss
           at the alpha levels.
  fit   -- every ablation arm (iqn_size_study.arms) at every (size, replicate, statistic), predicted at
           each cell's true (mu_htautau, TES) -> predictions_path, with a fit log (time, training length).
  plot  -- relative MSE against the MC quantiles (MC truth from qr_size_vs_asymptotic.py --stage mc) of
           the IQN arms, CatBoost (default and CV-tuned, if run) and Wilks / C_S; the error tables, the
           paired ablation table, and figures: IQN vs. CatBoost, all IQN arms, the ablation ratios, the
           selected hyperparameters.

Split runs: --sizes / --part per host or GPU, as for qr_size_vs_asymptotic.py.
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

from nsbi_common_utils import iqn_size_study

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import load_config, load_statistics_config
from qr_size_vs_asymptotic import CELL_COLS, cell_grid, asymptotic_estimates, pool_bounds

warnings.filterwarnings("ignore", category=RuntimeWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="IQN training size vs. asymptotic cutoffs, against MC.")
    args = iqn_size_study.add_arguments(parser).parse_args()
    full = load_config(args.config)
    cfg, qr_train = full["qr_size_study"], full["train_quantile_regression"]
    ts = qr_train["test_statistics"]
    scan_grid = np.linspace(ts["scan_range"][0], ts["scan_range"][1], ts["scan_size"])
    statistics_cfg = load_statistics_config(ts)
    alpha_levels = qr_train["quantile_regression"]["alpha_levels"]
    cells = cell_grid(cfg, scan_grid)
    iqn_size_study.run_study(
        args, full, list(statistics_cfg), alpha_levels, CELL_COLS, cells,
        cfg.get("pool_path", qr_train["output"]["results_path"]),
        lambda: asymptotic_estimates(qr_train, scan_grid, statistics_cfg, alpha_levels, cells, pool_bounds(full)),
        "FAIR_universe_Higgs_tautau", "Higgs-tautau", logger)


if __name__ == "__main__":
    main()
