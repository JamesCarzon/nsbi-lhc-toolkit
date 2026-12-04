"""Neyman-construction schematic drawn from the FAIR Universe (Higgs) histogram model (see paper_style.py).

Three panels: (I) the LRS of the Asimov dataset at mu* = 1, TES nominal, against the tested mu, with the true
value starred; (II) the critical values (68% Wilks, as used for the LRS throughout); (III) the confidence
interval where the curve lies below them. Reads output/asimov_curves.npz (asimov_test_statistic_curves.py
--stage compute), whose (TES pull 0, mu* = 1) cell is index "11".
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

import paper_style

HERE = os.path.dirname(os.path.abspath(__file__))
XLIM, YLIM = (0.0, 3.0), (0.0, 6.0)
AX_XLIM, AX_YLIM = (0.0, 3.25), (0.0, 6.5)  # room for the arrowheads past the last ticks
MU_STAR = 1.0
CELL = "11"  # (TES pull 0, mu* = 1) in asimov_curves.npz


def crossings(grid, T, C):
    """mu values where T - C changes sign, by linear interpolation."""
    f = T - C
    idx = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    return [grid[i] - f[i] * (grid[i + 1] - grid[i]) / (f[i + 1] - f[i]) for i in idx]


def arrow_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(2.5)
    ax.plot(1, 0, ">k", ms=14, transform=ax.transAxes, clip_on=False)
    ax.plot(0, 1, "^k", ms=14, transform=ax.transAxes, clip_on=False)
    ax.set_xlim(*AX_XLIM)
    ax.set_ylim(*AX_YLIM)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel(r"$\mu$")
    ax.xaxis.set_label_coords(0.97, -0.07)
    ax.set_ylabel(r"$\lambda(\mathcal{D};\mu)$")


def star(ax, alpha=1.0):
    ax.plot(MU_STAR, 0, marker="*", ms=26, mfc="white", mec="crimson", mew=1.8, alpha=alpha,
            zorder=6, clip_on=False)


def plot(npz, out_dir):
    paper_style.apply()
    d = np.load(npz)
    grid, T, C = d["grid"], d[f"LRS_T_{CELL}"], d[f"LRS_C68_{CELL}"]
    assert grid.min() <= XLIM[0] and grid.max() >= XLIM[1], "scan grid does not cover the plotted range"
    assert np.isclose(d["mu_true"][1], MU_STAR) and np.isclose(d["tes_true"][1], 0.0)
    keep = (grid >= AX_XLIM[0]) & (grid <= AX_XLIM[1])  # draw to the arrowheads; the axes clip
    g, t, c = grid[keep], T[keep], C[keep]
    lo, hi = crossings(grid, T, C)
    print(f"68% interval: [{lo:.4f}, {hi:.4f}]")

    color, crit_color = paper_style.LRS_COLOR, "gray"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for ax, numeral in zip(axes, ("I", "II", "III")):
        arrow_axes(ax)
        ax.text(0.78, 0.86, rf"\textbf{{{numeral}}}", transform=ax.transAxes, fontsize=26, ha="center")

    ax = axes[0]
    ax.plot(g, t, color=color, lw=3.5, zorder=3)
    ax.axvline(MU_STAR, color="crimson", ls=(0, (4, 2)), lw=2.5, zorder=2)
    star(ax)
    ax.text(2.7, 1.5, r"\textbf{LRS}", color=color, fontsize=22, ha="center")

    ax = axes[1]
    ax.plot(g, c, color=crit_color, lw=3.5, zorder=3)
    ax.text(2.95, c[-1] + 0.35, r"\textbf{Critical values}", fontsize=20, ha="right", va="bottom")

    ax = axes[2]
    ax.plot(g, t, color=color, lw=3.5, alpha=0.45, zorder=3)
    ax.plot(g, c, color=crit_color, lw=3.5, alpha=0.45, zorder=2)
    star(ax, alpha=0.5)
    bar_y = -0.33
    for x in (lo, hi):
        ax.plot(x, np.interp(x, grid, C), "o", color=color, ms=11, zorder=5)
        ax.plot([x, x], [np.interp(x, grid, C) / AX_YLIM[1], bar_y], transform=ax.get_xaxis_transform(),
                color=color, ls=":", lw=3, clip_on=False, zorder=4)
    ax.add_patch(plt.Rectangle((lo, bar_y - 0.02), hi - lo, 0.04, transform=ax.get_xaxis_transform(),
                               fill=False, ec=color, lw=3.5, clip_on=False))
    ax.text((lo + hi) / 2, bar_y - 0.06, r"\textbf{Confidence interval}", transform=ax.get_xaxis_transform(),
            fontsize=20, ha="center", va="top")

    paper_style.frame_figure(fig, "Neyman construction", suptitle_size=26, suptitle_y=0.965)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.30, wspace=0.32)
    stem = os.path.join(out_dir, "neyman_construction_higgs")
    paper_style.save(fig, stem)
    print(f"saved {stem}.pdf/.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out_dir", default=os.path.join(HERE, "output"))
    args = parser.parse_args()
    plot(os.path.join(args.out_dir, "asimov_curves.npz"), args.out_dir)


if __name__ == "__main__":
    main()
