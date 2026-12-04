"""Gaussian-mixture coverage lines (C_S construction study), in the style of
gaussian_mixture_coverage_lines_pair_std1.0_df5_std0.5_df5_1sigma.pdf (see paper_style.py).

Merges the original asymptotic (C_S) construction study (seed 77, 1000 toys per cell) with the 2026-11-06 retry
(config.retry_nu05.yaml: seed 177, 2000 toys per cell at mu* in {0.6, 0.8, 1.0, 1.2, 1.4}, nu* in {0.45, 0.5})
into construction_study/construction_results_asymptotic_asimov_merged.csv, with a `run` column since both runs
number their toys from 0. Cells present in both runs pool their toys. One figure per level: rows nu*
(-0.5, 0, 0.5; the nu* = 0.45 control is merged but not drawn), columns the wide and narrow foci, LRS and FTS
coverage vs. mu*.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import paper_style

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "examples", "gaussian_mixture_spike_slab", "output")
RUNS = {"original": os.path.join(OUT, "construction_study", "construction_results_asymptotic_asimov.csv"),
        "retry_nu05": os.path.join(OUT, "construction_study_retry_nu05", "construction_results_asymptotic_asimov.csv")}
MERGED = os.path.join(OUT, "construction_study", "construction_results_asymptotic_asimov_merged.csv")
COLUMNS = {"Wide": ("FTS_std1.0_df5", 1.0), "Narrow": ("FTS_std0.5_df5", 0.5)}  # statistic, focus std
FOCUS_CENTER = 1.0
NU_ROWS = [-0.5, 0.0, 0.5]
LEVELS = {1: 0.6827, 2: 0.9545}


def merge():
    frames = [pd.read_csv(path).assign(run=run) for run, path in RUNS.items()]
    merged = pd.concat(frames, ignore_index=True)
    merged.to_csv(MERGED, index=False)
    print(f"wrote {MERGED} ({len(merged)} toys)")
    return merged


def coverage_table(merged, sigma):
    cols = ["LRS"] + [stat for stat, _ in COLUMNS.values()]
    g = merged.groupby(["nu_true", "mu_true"])
    table = g.size().rename("n").to_frame()
    for stat in cols:
        table[stat] = g[f"{stat}_{sigma}sigma_covered"].mean()
    return table.reset_index()


def figure(table, sigma, out_dir):
    nominal = 100 * LEVELS[sigma]
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 8.2), sharex=True)
    for j, (title, (stat, std)) in enumerate(COLUMNS.items()):
        for i, nu in enumerate(NU_ROWS):
            ax = axes[i, j]
            t = table[np.isclose(table.nu_true, nu)].sort_values("mu_true")
            for x, alpha in ((FOCUS_CENTER - std, 0.5), (FOCUS_CENTER, 1.0), (FOCUS_CENTER + std, 0.5)):
                ax.axvline(x, color="red", alpha=alpha, ls=(0, (3, 1.5)), lw=2.5, zorder=1)
            ax.plot([0, 3], [nominal, nominal], color="darkgray", ls="--", lw=2.5, zorder=2)
            ax.plot(t.mu_true, 100 * t["LRS"], color=paper_style.LRS_COLOR, lw=4, zorder=3)
            ax.plot(t.mu_true, 100 * t[stat], color=paper_style.FTS_COLOR, lw=4, zorder=4)
            ax.set_xlim(0, 3)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100])
            ax.set_ylabel(r"Coverage [\%]")
            if i == 0:
                ax.set_title(title)
            if i == 2:
                ax.set_xlabel(r"True signal, $\mu^*$")
            if j == 0:
                ax.annotate(rf"$\nu^* = {nu:.1f}$", xy=(-0.2, 0.5), xycoords="axes fraction", rotation=90,
                            ha="center", va="center", fontsize=22)
    axes[0, 0].legend([Line2D([], [], color=paper_style.LRS_COLOR, lw=4), Line2D([], [], color=paper_style.FTS_COLOR, lw=4)],
                      ["LRS", "FTS"], loc="lower left")
    paper_style.frame_figure(fig, "Gaussian mixture", suptitle_size=28, suptitle_y=0.975)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.09, hspace=0.18, wspace=0.13)
    stem = os.path.join(out_dir, f"gaussian_mixture_coverage_lines_pair_std1.0_df5_std0.5_df5_{sigma}sigma")
    paper_style.save(fig, stem)
    print(f"saved {stem}.pdf/.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out_dir", default=os.path.join(HERE, "output"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    paper_style.apply()
    merged = merge()
    for sigma in LEVELS:
        table = coverage_table(merged, sigma)
        table.to_csv(os.path.join(args.out_dir, f"gaussian_mixture_coverage_merged_{sigma}sigma.csv"), index=False)
        figure(table, sigma, args.out_dir)


if __name__ == "__main__":
    main()
