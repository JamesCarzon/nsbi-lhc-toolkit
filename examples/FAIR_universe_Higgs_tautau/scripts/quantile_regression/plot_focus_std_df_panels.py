"""Focus-function exploration (TODO.txt): reads construction_study's
`construction_summary.csv` (produced by run_construction_study.py after it's
been rerun with the FTS_std{std}_df{df} statistics from
solve_focus_scales.py / config.pipeline.yaml) and, for each fixed target std
in {0.125, 0.25, 0.5, 1.0}, draws one 4-panel figure (one panel per
df in {5, 10, 20, Gaussian df=inf}) of construction-study performance
(coverage and average CI length) vs. true mu_htautau, at both configured
confidence levels, with LRS shown as a reference curve in every panel.

Run after train_quantile_regression.py + run_construction_study.py have
been rerun with the new focus configs.
"""
import argparse
import logging
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mplhep as hep

import sys
# Shared modules (toy_study, ...) live one level up, in scripts/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from toy_study import load_config
from solve_focus_scales import STD_GRID, DF_GRID

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)

FTS_COLOR = "tab:blue"
LRS_COLOR = "gray"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot 4-panel (one panel per df) construction-study performance "
                     "figures, one figure per fixed focus std dev."
    )
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    return parser.parse_args()


def _df_label(df):
    return "inf" if np.isinf(df) else str(df)


def make_figure(summary, mu_grid, alpha_levels, std, out_path):
    fig, axes = plt.subplots(1, len(DF_GRID), figsize=(4.5 * len(DF_GRID), 4), sharey=True)
    for ax, df in zip(axes, DF_GRID):
        name = f"FTS_std{std}_df{_df_label(df)}"
        ax_len = ax.twinx()
        for lvl, alpha_style in zip(alpha_levels, (1.0, 0.4)):
            sigma = lvl["sigma"]
            cov_col = f"{name}_{sigma}sigma_coverage"
            len_col = f"{name}_{sigma}sigma_avg_length"
            lrs_cov_col = f"LRS_{sigma}sigma_coverage"
            lrs_len_col = f"LRS_{sigma}sigma_avg_length"

            ax.plot(summary["mu_true"], summary[cov_col], color=FTS_COLOR, linestyle="-",
                     alpha=alpha_style, marker="o", markersize=3, label=f"{sigma}$\\sigma$ coverage" if df == DF_GRID[0] else None)
            ax.plot(summary["mu_true"], summary[lrs_cov_col], color=LRS_COLOR, linestyle="-",
                     alpha=alpha_style, linewidth=1.0)
            ax.axhline(lvl["alpha"], color=LRS_COLOR, linestyle=":", linewidth=1.0, alpha=alpha_style)

            ax_len.plot(summary["mu_true"], summary[len_col], color=FTS_COLOR, linestyle="--",
                        alpha=alpha_style, marker="s", markersize=3, label=f"{sigma}$\\sigma$ length" if df == DF_GRID[0] else None)
            ax_len.plot(summary["mu_true"], summary[lrs_len_col], color=LRS_COLOR, linestyle="--",
                        alpha=alpha_style, linewidth=1.0)

        ax.set_title(f"df={_df_label(df)}", fontsize=11)
        ax.set_xlabel(r"$\mu_{h\tau\tau}$ (true)")
        ax.set_ylim(0, 1)
        if df == DF_GRID[0]:
            ax.set_ylabel("coverage (solid)")
        if df == DF_GRID[-1]:
            ax_len.set_ylabel("avg. CI length (dashed)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(f"FTS coverage/length vs. LRS (gray), focus std={std}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    construction_cfg = cfg["construction_study"]
    alpha_levels = cfg["train_quantile_regression"]["quantile_regression"]["alpha_levels"]

    summary_path = construction_cfg["output"]["summary_path"]
    plots_dir = construction_cfg["output"]["plots_dir"]
    mu_grid = construction_cfg["grid"]["mu_htautau"]

    summary = pd.read_csv(summary_path)
    # Average over the TES grid at each mu (mirrors save_boxplot's grouping).
    summary = summary.groupby("mu_true", as_index=False).mean(numeric_only=True)

    out_dir = os.path.join(plots_dir, "focus_std_df_panels")
    os.makedirs(out_dir, exist_ok=True)
    for std in STD_GRID:
        out_path = os.path.join(out_dir, f"std_{std}.pdf")
        make_figure(summary, mu_grid, alpha_levels, std, out_path)


if __name__ == "__main__":
    main()
