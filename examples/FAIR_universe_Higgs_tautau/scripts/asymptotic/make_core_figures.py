"""Core results figures: the construction study's coverage and interval-length boxplots with
Asimov-width (C_S) critical values (Wilks for LRS), at the nominal sample size.

From the C_S construction summary (output/construction_study/construction_summary_asymptotic_asimov.csv,
written by run_construction_study.py --approximation asimov) this draws the same boxplots as the
construction study itself (perform_construction_study's plot_construction_boxplots: x = true mu, boxes
= spread over the nuisance grid) into output/figures/construction_C_S/ (all statistics per level) and
.../paired/ (LRS vs. each FTS focus). Reads only the summary, so it reruns in seconds. Every study runs
at the nominal sample size (x1); C_A and C_B are no longer reported (2026-10-14).
"""
import os

# Plotting only: never needs an accelerator (JAX is imported via the shared modules). Before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import sys
import argparse
import logging

import pandas as pd

from nsbi_common_utils import cutoff_comparison
# Shared modules (toy_study, ...) live one level up, in scripts/; the plotting in scripts/quantile_regression/.
_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import load_config, load_statistics_config
from perform_construction_study import plot_construction_boxplots

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

FIGURES_DIR = "./output/figures/construction_C_S"


def main():
    parser = argparse.ArgumentParser(description="Core C_S construction-study boxplots.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    args = parser.parse_args()

    full_config = load_config(args.config)
    cfg = full_config["construction_study"]
    statistic_names = list(load_statistics_config(cfg["test_statistics"]))
    alpha_levels = full_config["train_quantile_regression"]["quantile_regression"]["alpha_levels"]
    mu_grid = cfg["grid"]["mu_htautau"]

    entries = [path for method, scale, path in
               cutoff_comparison.discover_construction_summaries(cfg["output"]["summary_path"])
               if method == "C_S" and scale == 1]
    if not entries:
        logger.warning("No C_S construction summary found; run run_construction_study.py --approximation asimov first.")
        return
    logger.info(f"{entries[0]} -> {FIGURES_DIR}")
    plot_construction_boxplots(pd.read_csv(entries[0]), statistic_names, alpha_levels, mu_grid, FIGURES_DIR,
                               title=r"$C_S$ cutoffs (Wilks for LRS)", paired_dir=os.path.join(FIGURES_DIR, "paired"))
    logger.info(f"Core figures in {FIGURES_DIR}.")


if __name__ == "__main__":
    main()
