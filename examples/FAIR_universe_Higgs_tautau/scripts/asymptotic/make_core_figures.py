"""Core results figures: the construction study's coverage and interval-length boxplots with
Gaussian-product (C_B) critical values, at every sample-size (yield) scale that has results.

For each C_B construction summary (output/construction_study/construction_summary_asymptotic_product
[_x{k}].csv, written by run_construction_study.py --approximation product [--yield_scale k]) this
draws the same boxplots as the construction study itself (perform_construction_study's
plot_construction_boxplots: x = true mu, boxes = spread over the nuisance grid), titled with the
scale, into output/figures/construction_C_B/k{k}/ (all statistics per level) and .../k{k}/paired/
(LRS vs. each FTS focus). Reads only the summaries, so it reruns in seconds.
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

FIGURES_DIR = "./output/figures/construction_C_B"


def main():
    parser = argparse.ArgumentParser(description="Core C_B construction-study boxplots at every sample size.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    args = parser.parse_args()

    full_config = load_config(args.config)
    cfg = full_config["construction_study"]
    statistic_names = list(load_statistics_config(cfg["test_statistics"]))
    alpha_levels = full_config["train_quantile_regression"]["quantile_regression"]["alpha_levels"]
    mu_grid = cfg["grid"]["mu_htautau"]

    entries = [(scale, path) for method, scale, path in
               cutoff_comparison.discover_construction_summaries(cfg["output"]["summary_path"]) if method == "C_B"]
    if not entries:
        logger.warning("No C_B construction summaries found; run run_construction_study.py --approximation product first.")
    for scale, path in sorted(entries):
        out_dir = os.path.join(FIGURES_DIR, f"k{scale:g}")
        logger.info(f"Scale {scale:g}: {path} -> {out_dir}")
        plot_construction_boxplots(pd.read_csv(path), statistic_names, alpha_levels, mu_grid, out_dir,
                                   title=rf"$C_B$ cutoffs, sample size $\times${scale:g}",
                                   paired_dir=os.path.join(out_dir, "paired"))
    logger.info(f"Core figures for {len(entries)} scale(s) in {FIGURES_DIR}.")


if __name__ == "__main__":
    main()
