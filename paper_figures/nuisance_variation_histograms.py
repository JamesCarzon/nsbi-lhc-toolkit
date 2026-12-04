"""Nuisance-parameter variation histograms for both examples, in the style of
calibration_mc_vs_formula_*.pdf (see paper_style.py).

* Gaussian mixture: expected yields (pos + neg, mu = 1) in the SR binning of
  config_fit_histogram.yml for nu = -0.5, 0, +0.5, from the saved datasets.
* Higgs: Asimov (expected) yields of hadronic-tau pT, mu = 1, under tau energy
  scale z = 0.998, 1.0, 1.002, the TES Down/nominal/Up templates of the
  histogram model (config.pipeline.yaml: TES_dn tes = 0.998, TES_up
  tes = 1.002). Each histogram is the FAIR Universe public data weighted by its
  event weights, with PRI_had_pt * z (what systematics(tes=z,
  dopostprocess=False) does to this variable). No sampling, so the three
  curves differ only by the scale.

Run with the fair2 environment (needs uproot, pyarrow, LaTeX + ghostscript).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import uproot
from matplotlib.lines import Line2D

import paper_style

HERE = os.path.dirname(os.path.abspath(__file__))
GMM_DATA_DIR = os.path.join(HERE, "..", "examples", "gaussian_mixture_spike_slab", "saved_datasets")
TES_VALUES = (0.998, 1.0, 1.002)  # TES Down / nominal / Up templates
FAIR_PARQUET = os.path.expanduser(
    "~/research/focus-np-project/submodules/FAIR_Universe_dataset/public_data/"
    "FAIR_Universe_HiggsML_data.parquet")


def variation_figure(edges, hists, labels, xlabel, ylabel, suptitle, xlim=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    for h, style in zip(hists, paper_style.VARIATION_STYLES):
        ax.stairs(h, edges, linewidth=2.5, **style)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(*(xlim or (edges[0], edges[-1])))
    ax.set_ylim(bottom=0)

    paper_style.frame_figure(fig, suptitle, suptitle_size=24, suptitle_y=0.965)
    handles = [Line2D([], [], linewidth=2.5, **s) for s in paper_style.VARIATION_STYLES]
    paper_style.bottom_legend(fig, handles, labels, y=0.025)
    fig.subplots_adjust(left=0.16, right=0.95, top=0.82, bottom=0.27)
    return fig


def variation_ratio_figure(edges, hists, labels, xlabel, ylabel, suptitle, nominal=1):
    """Alternate layout: log-scale yields on top, (variation / nominal - 1) per bin below."""
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(6, 6.4), sharex=True,
                                  gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.06))
    ref = np.asarray(hists[nominal], dtype=float)
    for h, style in zip(hists, paper_style.VARIATION_STYLES):
        ax.stairs(h, edges, linewidth=2.5, **style)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(ref > 0, np.asarray(h, dtype=float) / ref - 1, np.nan)
        rax.stairs(100 * ratio, edges, linewidth=2.5, **style)
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_xlim(edges[0], edges[-1])
    rax.axhline(0, color="gray", lw=1, zorder=0)
    rax.set_ylabel(r"Ratio $- 1$ [\%]")
    rax.set_xlabel(xlabel)

    paper_style.frame_figure(fig, suptitle, suptitle_size=24, suptitle_y=0.97)
    handles = [Line2D([], [], linewidth=2.5, **s) for s in paper_style.VARIATION_STYLES]
    paper_style.bottom_legend(fig, handles, labels, y=0.02)
    fig.subplots_adjust(left=0.18, right=0.95, top=0.86, bottom=0.22)
    return fig


def gmm_figure(out_dir):
    edges = np.arange(-3.0, 6.0, 1.0)
    hists = []
    for variation in ("nu_dn", "nominal", "nu_up"):
        with uproot.open(os.path.join(GMM_DATA_DIR, f"dataset_{variation}.root")) as f:
            h = np.zeros(len(edges) - 1)
            for tree in ("tree_pos", "tree_neg"):
                a = f[tree].arrays(["x1", "weights"], library="np")
                h += np.histogram(a["x1"], bins=edges, weights=a["weights"])[0]
        hists.append(h)

    fig = variation_figure(edges, hists,
                           [r"$\nu = -0.5$", r"$\nu = 0$", r"$\nu = 0.5$"],
                           xlabel=r"$x$", ylabel=r"Expected number of events",
                           suptitle="Gaussian mixture")
    paper_style.save(fig, os.path.join(out_dir, "gmm_nu_variations"))


def higgs_figure(out_dir):
    table = pq.read_table(FAIR_PARQUET, columns=["PRI_had_pt", "weights"])
    had_pt = table.column("PRI_had_pt").to_numpy()
    weights = table.column("weights").to_numpy()
    del table

    bin_width = 5.0
    edges = np.arange(15.0, 150.0 + bin_width, bin_width)
    hists = [np.histogram(had_pt * z, bins=edges, weights=weights)[0] for z in TES_VALUES]
    print("Asimov total yield %.4g; max |Up/Nominal - 1| per bin %.3g" % (
        hists[1].sum(), np.max(np.abs(hists[2][hists[1] > 0] / hists[1][hists[1] > 0] - 1))))

    fig = variation_figure(edges, hists,
                           [rf"$\alpha_{{\rm TES}} = {z:g}$" for z in TES_VALUES],
                           xlabel=r"Hadronic $\tau$ transverse momentum [GeV]",
                           ylabel=r"Expected number of events",
                           suptitle="Higgs measurement")
    ax = fig.axes[0]
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    paper_style.save(fig, os.path.join(out_dir, "higgs_tes_variations"))

    fig = variation_ratio_figure(edges, hists,
                                 [rf"$\alpha_{{\rm TES}} = {z:g}$" for z in TES_VALUES],
                                 xlabel=r"Hadronic $\tau$ transverse momentum [GeV]",
                                 ylabel=r"Expected number of events",
                                 suptitle="Higgs measurement")
    paper_style.save(fig, os.path.join(out_dir, "higgs_tes_variations_log_ratio"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out_dir", default=os.path.join(HERE, "output"))
    parser.add_argument("--only", choices=["gmm", "higgs"])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    paper_style.apply()
    if args.only != "higgs":
        gmm_figure(args.out_dir)
    if args.only != "gmm":
        higgs_figure(args.out_dir)


if __name__ == "__main__":
    main()
