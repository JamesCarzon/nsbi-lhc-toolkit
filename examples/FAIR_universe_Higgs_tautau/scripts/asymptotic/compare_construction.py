"""Compare the construction studies run with QR and Asimov-width (C_S; Wilks for LRS) critical values,
at the nominal sample size. Both are paired toy by toy (same seeds), so differences are the critical
values' alone. Summaries of C_A / C_B or other yield scales, if present, are ignored (2026-10-14).

Reads every construction summary next to the construction_study block's summary_path
(nsbi_common_utils.cutoff_comparison.discover_construction_summaries) and writes
output/construction_study/construction_comparison.csv (one row per scale, true (mu, TES),
statistic, level and method: coverage, interval-length mean and quartiles, empty-interval rate) and
the figures in output/plots/construction_comparison/. Cheap: rerun whenever more results arrive.
"""
import os

# Plotting only: never needs an accelerator (JAX is imported via the shared modules). Before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import sys
import argparse
import logging

import matplotlib

from nsbi_common_utils import cutoff_comparison
# Shared modules (toy_study, ...) live one level up, in scripts/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from toy_study import load_config, load_statistics_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Compare QR and C_S construction studies.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    args = parser.parse_args()

    full_config = load_config(args.config)
    cfg = full_config["construction_study"]
    statistic_names = list(load_statistics_config(cfg["test_statistics"]))
    alpha_levels = full_config["train_quantile_regression"]["quantile_regression"]["alpha_levels"]

    summary_path = cfg["output"]["summary_path"]
    entries = [e for e in cutoff_comparison.discover_construction_summaries(summary_path)
               if e[0] in ("QR", "C_S") and e[1] == 1]
    for method, scale, path in entries:
        logger.info(f"{method:>3} at scale {scale:g}: {path}")
    table = cutoff_comparison.compare_construction(entries, "tes_true", statistic_names, alpha_levels)

    out_csv = os.path.join(os.path.dirname(summary_path), "construction_comparison.csv")
    table.to_csv(out_csv, index=False)
    logger.info(f"Saved {out_csv} ({len(table)} rows).")

    plots_dir = os.path.join(os.path.dirname(cfg["output"]["plots_dir"].rstrip("/")), "construction_comparison")
    matplotlib.rcdefaults()  # toy_study switches the global style to mplhep's on import
    cutoff_comparison.make_construction_figures(table, plots_dir, nominal_nuisance=0.0, nuisance_label="TES")
    logger.info(f"Saved figures to {plots_dir}.")


if __name__ == "__main__":
    main()
