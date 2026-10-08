"""Focus-function exploration (TODO.txt): for each fixed focus std in
{0.125, 0.25, 0.5, 1.0}, produces two SEPARATE figures -- one for coverage,
one for average CI length -- each with 4 panels side by side (one per
df in {5, 10, 20, Gaussian df=inf}), sharing a common y-axis across all 4
panels so the df comparison is direct (unlike
plot_focus_std_df_panels.py's combined twin-axis version, where coverage
and length share one panel via a secondary axis and aren't independently
scaled for cross-df comparison).

Run after train_quantile_regression.py + run_construction_study.py have
been rerun with the focus configs from solve_focus_scales.py.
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
        description="Per-std, side-by-side-by-df coverage and length figures, shared y-axis per figure."
    )
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--sigma_level", type=int, default=1, help="Confidence level (1 or 2) to plot.")
    return parser.parse_args()


def _df_label(df):
    return "inf" if np.isinf(df) else str(df)


def _mu_min_mean_max(summary, col):
    """Per-mu_true (mean, min, max) across the TES grid, for a fixed column."""
    g = summary.groupby("mu_true")[col]
    return g.mean(), g.min(), g.max()


def make_metric_figure(summary, std, lvl, alpha, metric, ylabel, out_path, reference_line=None, ylim=None):
    """metric: 'coverage' or 'avg_length'. One panel per df, sharing a
    y-axis across all 4 panels (fixed at this std) for direct comparison).
    `summary` is the raw per-(mu_true, tes_true) table (NOT pre-averaged
    over TES) -- each mu's line is the mean across the TES grid, shaded
    with the min-max range across TES at that mu, so the nuisance-driven
    spread stays visible instead of being collapsed away."""
    fig, axes = plt.subplots(1, len(DF_GRID), figsize=(4.2 * len(DF_GRID), 4.2), sharey=True)

    cols = [f"FTS_std{std}_df{_df_label(df)}_{lvl}sigma_{metric}" for df in DF_GRID]
    lrs_col = f"LRS_{lvl}sigma_{metric}"
    if ylim is None:
        y_min = min(summary[cols + [lrs_col]].min())
        y_max = max(summary[cols + [lrs_col]].max())
        pad = 0.05 * (y_max - y_min) if y_max > y_min else 0.05
        ylim = (max(0.0, y_min - pad), y_max + pad)

    lrs_mean, lrs_min, lrs_max = _mu_min_mean_max(summary, lrs_col)

    for ax, df, col in zip(axes, DF_GRID, cols):
        fts_mean, fts_min, fts_max = _mu_min_mean_max(summary, col)

        ax.fill_between(fts_mean.index, fts_min, fts_max, color=FTS_COLOR, alpha=0.2, linewidth=0)
        ax.plot(fts_mean.index, fts_mean, color=FTS_COLOR, marker="o", markersize=3,
                linewidth=1.5, label="FTS")

        ax.fill_between(lrs_mean.index, lrs_min, lrs_max, color=LRS_COLOR, alpha=0.2, linewidth=0)
        ax.plot(lrs_mean.index, lrs_mean, color=LRS_COLOR, linestyle="--",
                linewidth=1.2, label="LRS")

        if reference_line is not None:
            ax.axhline(reference_line, color=LRS_COLOR, linestyle=":", linewidth=1.0)
        ax.set_title(f"df={_df_label(df)}", fontsize=12)
        ax.set_xlabel(r"$\mu_{h\tau\tau}$ (true)", fontsize=10)
        ax.set_ylim(*ylim)

    axes[0].set_ylabel(ylabel, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(rf"{ylabel} vs. $\mu_{{h\tau\tau}}$, focus std={std}, {lvl}$\sigma$ "
                 r"(shaded band = range across TES)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.splitext(out_path)[0] + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    construction_cfg = cfg["construction_study"]
    alpha_levels = cfg["train_quantile_regression"]["quantile_regression"]["alpha_levels"]
    lvl = args.sigma_level
    alpha = next(l["alpha"] for l in alpha_levels if l["sigma"] == lvl)

    summary_path = construction_cfg["output"]["summary_path"]
    plots_dir = construction_cfg["output"]["plots_dir"]

    summary = pd.read_csv(summary_path)

    out_dir = os.path.join(plots_dir, "focus_std_df_panels")
    os.makedirs(out_dir, exist_ok=True)
    for std in STD_GRID:
        make_metric_figure(
            summary, std, lvl, alpha, metric="coverage",
            ylabel=f"Coverage proportion ({lvl}$\\sigma$)",
            out_path=os.path.join(out_dir, f"coverage_std{std}_{lvl}sigma.pdf"),
            reference_line=alpha, ylim=(0.0, 1.0),
        )
        make_metric_figure(
            summary, std, lvl, alpha, metric="avg_length",
            ylabel=f"Average CI length ({lvl}$\\sigma$)",
            out_path=os.path.join(out_dir, f"length_std{std}_{lvl}sigma.pdf"),
        )


if __name__ == "__main__":
    main()
