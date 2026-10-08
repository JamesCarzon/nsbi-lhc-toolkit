"""Paired per-toy length-difference figure: LRS_length - FTS_length,
computed toy-by-toy (both statistics share the same toy, since
perform_construction_study.py evaluates every named statistic on the same
simulated data), then boxed by true sigma (nuisance) within one panel per
true mu.

Marginal length boxplots (LRS's box next to FTS's box) can look like
"no difference" purely from toy-to-toy variance even when the two
statistics are consistently different on every single toy -- pairing
removes that shared variance and isolates the real effect, the same reason
a paired t-test has more power than an unpaired one for matched data.
"""
import argparse
import logging
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import gaussian_location_model as glm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paired per-toy LRS-vs-FTS length-difference boxplots."
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--sigma_level", type=int, default=1, help="Confidence level (1 or 2) to plot.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = glm.load_config(args.config)
    cs_cfg = cfg["construction_study"]
    ts_cfg = cfg["test_statistics"]

    statistics_cfg = glm.load_statistics_config(ts_cfg)
    fts_names = [name for name in statistics_cfg if name != "LRS"]

    results_path = cs_cfg["output"]["results_path"]
    plots_dir = cs_cfg["output"]["plots_dir"]
    lvl = args.sigma_level

    df = pd.read_csv(results_path)
    for name in fts_names:
        df[f"diff_{name}"] = df[f"LRS_{lvl}sigma_length"] - df[f"{name}_{lvl}sigma_length"]

    mu_values = sorted(df["mu_true"].unique())
    sigma_values = sorted(df["sigma_true"].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    fig, axes = plt.subplots(1, len(mu_values), figsize=(4.2 * len(mu_values), 5), sharey=True)
    if len(mu_values) == 1:
        axes = [axes]

    n_series = len(fts_names)
    positions_base = np.arange(len(sigma_values)) * (n_series + 1)

    for ax, mu in zip(axes, mu_values):
        sub = df[np.isclose(df["mu_true"], mu)]
        legend_handles = []
        for i, name in enumerate(fts_names):
            data = [sub.loc[np.isclose(sub["sigma_true"], s), f"diff_{name}"].values for s in sigma_values]
            positions = positions_base + i
            bp = ax.boxplot(data, positions=positions, widths=0.8, patch_artist=True, showfliers=False)
            for box in bp["boxes"]:
                box.set_facecolor(colors[i % len(colors)])
            legend_handles.append(bp["boxes"][0])

        ax.axhline(0.0, color="black", linewidth=1.0, linestyle="-")
        ax.set_xticks(positions_base + (n_series - 1) / 2)
        ax.set_xticklabels([f"{s:g}" for s in sigma_values])
        ax.set_xlabel(r"$\sigma$ (true)", fontsize=11)
        ax.set_title(rf"$\mu={mu:g}$", fontsize=12)

    axes[0].set_ylabel(rf"per-toy length difference: LRS $-$ FTS ({lvl}$\sigma$)", fontsize=11)
    fig.legend(legend_handles, fts_names, loc="lower center", ncol=len(fts_names), frameon=False,
               bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(
        rf"Paired per-toy CI length difference (LRS $-$ FTS, {lvl}$\sigma$) vs. true $\sigma$, "
        r"by true $\mu$ (positive = FTS shorter)", fontsize=13,
    )
    fig.tight_layout()

    out_path = os.path.join(plots_dir, f"paired_length_diff_{lvl}sigma.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
