"""RelMSE of the asymptotic FTS cutoff against the Monte Carlo quantile vs. sample size n, from the
sample-size study's pooled table (output/sample_size_scaling_study/summary_pooled.csv, written by
sample_size_scaling.py's analysis stage). Reads only that table, so it reruns in seconds.

RelMSE = mean (Q_formula - Q_MC)^2 / mean Q_MC^2 over the study's (mu, nu) grid
(cutoff_comparison.pool), i.e. ||Q_formula - Q_MC||^2 / ||Q_MC||^2. Rows = confidence level,
columns = focus std (--stds), one line per focus df; n = nominal_rate * scale. Writes
relmse_vs_n[_{method}].pdf and the plotted rows as relmse_vs_n[_{method}].csv to the study's plots_dir.

Also writes a presentation version for the Gaussian foci only (df = inf):
relmse_vs_n_gaussian[_{method}].pdf / .csv -- columns Wide / Medium / Narrow (focus std 1, 0.5,
0.25), rows 1 sigma / 2 sigma cutoffs, log y shared by all panels, serif fonts, no legend.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # plotting only; JAX comes in via the shared modules
import sys
import argparse
import logging

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nsbi_common_utils import cutoff_comparison

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # shared modules in scripts/
from toy_study import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Presentation figure (Gaussian foci): column order and names, background and line colours.
WIDTH_LABELS = {1.0: "Wide", 0.5: "Medium", 0.25: "Narrow"}
BACKGROUND = "gainsboro"
LINE_COLOR = "#1c5cab"
XTICKS = [100, 300, 1000, 3000, 10000, 30000]


def plot_gaussian_relmse_vs_n(table, path, title="Gaussian mixture"):
    """RelMSE vs. sample size for the Gaussian foci (df = inf) of `table` (plot_relmse_vs_n's table,
    which must have the n column): rows = 1 sigma / 2 sigma cutoffs, columns = Wide / Medium / Narrow
    focus, one line per panel, log y with one range shared by every panel."""
    gauss = table[np.isinf(table["df"])]
    widths = [w for w in WIDTH_LABELS if (gauss["std"] == w).any()]
    sigmas = sorted(gauss["sigma"].unique())
    # Gainsboro figure background, white panels.
    style = {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
             "figure.facecolor": BACKGROUND, "axes.facecolor": "white", "savefig.facecolor": BACKGROUND}
    with plt.style.context("default"), plt.rc_context(style):  # independent of any global (mplhep) style
        fig, axes = plt.subplots(len(sigmas), len(widths), figsize=(3.3 * len(widths), 2.8 * len(sigmas)),
                                 sharex=True, sharey=True, squeeze=False)
        for r, sigma in enumerate(sigmas):
            for c, width in enumerate(widths):
                ax = axes[r][c]
                g = gauss[(gauss["sigma"] == sigma) & (gauss["std"] == width)].sort_values("n")
                ax.plot(g["n"], g["relmse"], color=LINE_COLOR, linewidth=2.4)
                ax.set_xscale("log")
                ax.set_xticks(XTICKS, [str(x) for x in XTICKS])
                ax.xaxis.set_minor_locator(plt.NullLocator())
                ax.set_xlim(gauss["n"].min() / 1.15, gauss["n"].max() * 1.15)
                ax.set_yscale("log")
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                if r == 0:
                    ax.set_title(WIDTH_LABELS[width], fontsize=16)
                if c == 0:
                    ax.set_ylabel("Relative MSE", fontsize=13)
                if r == len(sigmas) - 1:
                    ax.set_xlabel("Sample size", fontsize=13)
                ax.tick_params(labelsize=11.5, width=1.1, length=4)
        fig.tight_layout(rect=(0.04, 0, 1, 0.94))
        for r, sigma in enumerate(sigmas):  # row labels, left of the y-axis labels
            pos = axes[r][0].get_position()
            fig.text(0.008, (pos.y0 + pos.y1) / 2, f"{sigma}$\\sigma$ cutoffs", rotation=90,
                     ha="left", va="center", fontsize=16)
        fig.suptitle(title, fontsize=18, y=1.0)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, bbox_inches="tight", dpi=200)
        plt.close(fig)
    return gauss


def main():
    parser = argparse.ArgumentParser(description="RelMSE of the asymptotic FTS cutoff vs. sample size.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--stds", type=float, nargs="+", default=[0.25, 0.5, 1.0], help="Focus stds (columns).")
    parser.add_argument("--method", type=str, default="A",
                        help="Method in summary_pooled.csv: A (C_A, wide focus), B (C_B, Gaussian product), "
                             "QR or QR_nominal.")
    args = parser.parse_args()

    cfg = load_config(args.config)["sample_size_scaling_study"]
    pooled_path = os.path.join(os.path.dirname(cfg["output"]["summary_path"]), "summary_pooled.csv")
    pooled = pd.read_csv(pooled_path)
    matplotlib.rcdefaults()

    tag = "" if args.method == "A" else f"_{args.method}"
    pdf = os.path.join(cfg["output"]["plots_dir"], f"relmse_vs_n{tag}.pdf")
    table = cutoff_comparison.plot_relmse_vs_n(pooled, pdf, stds=tuple(args.stds), method=args.method,
                                               nominal_rate=cfg.get("nominal_rate"))
    csv = os.path.join(cfg["output"]["plots_dir"], f"relmse_vs_n{tag}.csv")
    table.to_csv(csv, index=False)
    logger.info(f"Saved {pdf} and {csv} ({len(table)} rows from {pooled_path}).")

    pdf = os.path.join(cfg["output"]["plots_dir"], f"relmse_vs_n_gaussian{tag}.pdf")
    gauss = plot_gaussian_relmse_vs_n(table, pdf)
    csv = pdf.replace(".pdf", ".csv")
    gauss.to_csv(csv, index=False)
    logger.info(f"Saved {pdf} and {csv} ({len(gauss)} rows).")


if __name__ == "__main__":
    main()
