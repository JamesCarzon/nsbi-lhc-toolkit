"""Shared matplotlib style matching calibration_mc_vs_formula_*.pdf.

Look: LaTeX (Computer Modern) text, light-gray figure panel with a black
frame, large serif suptitle, white axes with per-panel titles, thick lines,
and a single figure-level legend in a white box along the bottom edge.
"""
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FIG_FACECOLOR = "#dcdcdc"
FRAME_LW = 1.5

# Method colors used in the calibration figures; kept here so other figures
# avoid reusing them for unrelated meanings.
LRS_COLOR = "darkorange"
FTS_COLOR = "blue"

# Down / nominal / up colors for nuisance-parameter variations.
VARIATION_STYLES = [
    dict(color="mediumslateblue", linestyle="--"),
    dict(color="black", linestyle="-"),
    dict(color="seagreen", linestyle=":"),
]

RC = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{amsmath}",
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.linewidth": 1.0,
    "axes.facecolor": "white",
    "figure.facecolor": FIG_FACECOLOR,
    "savefig.facecolor": FIG_FACECOLOR,
    "lines.linewidth": 3.5,
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.edgecolor": "#cccccc",
    "legend.framealpha": 1.0,
}


def apply():
    mpl.rcParams.update(RC)


def frame_figure(fig, suptitle=None, suptitle_size=28, suptitle_y=0.97):
    """Add the black outer frame and (optionally) the large suptitle."""
    fig.patches.append(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                                 fill=False, edgecolor="black",
                                 linewidth=FRAME_LW * 2, zorder=-1))
    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=suptitle_size, y=suptitle_y)


def bottom_legend(fig, handles, labels, ncol=None, y=0.015, fontsize=13):
    """Single figure-level legend centred along the bottom edge."""
    return fig.legend(handles, labels, loc="lower center",
                      bbox_to_anchor=(0.5, y), ncol=ncol or len(labels),
                      fontsize=fontsize, handlelength=2.6)


def save(fig, path_stem, png_dpi=200):
    """Save the PDF, then rasterize it to PNG with ghostscript (matplotlib's
    usetex PNG path needs dvipng, which is not installed here)."""
    fig.savefig(f"{path_stem}.pdf")
    plt.close(fig)
    subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m",
                    f"-r{png_dpi}", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                    f"-sOutputFile={path_stem}.png", f"{path_stem}.pdf"], check=True)
