"""Mock of calibration_mc_vs_formula_fair_universe_1sigma with synthetic data,
used only to check paper_style against the original figure."""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import paper_style

paper_style.apply()
rng = np.random.default_rng(0)
budget = np.logspace(2, np.log10(2e5), 20)

panels = [("LRS", paper_style.LRS_COLOR, 3.5, 2e-5),
          ("FTS (Wide)", paper_style.FTS_COLOR, 1.4, 8e-6),
          ("FTS (Narrow)", paper_style.FTS_COLOR, 3.0, 4e-5)]

fig, axes = plt.subplots(3, 1, figsize=(6, 9))
for ax, (title, color, scale, asym) in zip(axes, panels):
    mc = scale / budget * rng.lognormal(0, 0.25, budget.size)
    ax.scatter(budget, mc, color=color, alpha=0.35, s=30, lw=0)
    ax.plot(budget, scale / budget, color=color)
    ax.axhline(asym, color=color, linestyle=":", lw=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(budget[0], budget[-1])
    ax.set_title(title)
    ax.set_ylabel(r"$\log(\mathrm{Error})$")
axes[-1].set_xlabel(r"$\log(\text{Total simulation budget})$")

paper_style.frame_figure(fig, "Higgs measurement")
handles = [Line2D([], [], color="black"), Line2D([], [], color="black", linestyle=":", lw=3)]
paper_style.bottom_legend(fig, handles, ["Monte Carlo (MC)", "Asymptotic cutoffs"])
fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.955), h_pad=1.5)
paper_style.save(fig, os.path.join(os.path.dirname(__file__), "output", "style_check_calibration"))
