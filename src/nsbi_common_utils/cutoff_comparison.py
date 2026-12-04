"""Compare critical values of the LRS and FTS test statistics from high-statistics Monte Carlo,
asymptotic formulas and quantile regression, as a function of sample size.

Input is a per-toy table (one row per pseudo-experiment) with columns

    scale, mu_true, nu_true, toy_index,
    log_je_true   log effective information of mu at the true (mu, nu),
    log_je_hat    log effective information at (mu_true, nu_hat(mu_true)),
    nu_hat_null   restricted MLE of the nuisance at mu_true (in the units QR was trained on),
    {name}_at_null  each statistic evaluated at mu_true,

where ``scale`` is the sample-size (yield) scale factor. Per (scale, mu_true, nu_true, statistic,
confidence level) this computes the Monte-Carlo quantile Q_MC (with a bootstrap standard error)
and, for each method, two things:

* ``estimate``: the method's value of the quantile at the truth -- the asymptotic formulas at
  J_e(theta_0), QR at (mu_true, nu_true);
* ``coverage``: the fraction of toys with statistic <= the method's per-toy plug-in cutoff -- the
  formulas at J_e(mu_true, nu_hat(mu_true)), QR at (mu_true, nu_hat(mu_true)) -- i.e. the
  coverage the method actually delivers when used as intended.

Methods (``asymptotics``): for FTS, ``A`` = wide-focus cutoff C_A (:func:`asymptotics.fts_cutoff`),
``B`` = Gaussian-product cutoff C_B (:func:`asymptotics.fts_cutoff_gaussian_product`, focus
moment-matched) and ``S`` = Asimov-width cutoff C_S (:func:`asymptotics.fts_cutoffs_asimov`; it needs
the model, so it is read from per-toy columns named by :func:`asimov_column` -- at the truth for the
estimate, at (mu_true, nu_hat(mu_true)) for the coverage -- and skipped when they are absent); for
LRS, ``Wilks``. Plus ``QR`` (the QR model trained at the same scale) and
``QR_nominal`` (the QR model trained at scale 1, applied at every scale), when the caller supplies
them. The regime of each FTS row is described by rho = J_e(theta_0) var_f (focus width relative to
the likelihood width) and a = sqrt(J_e(theta_0)) (mu_true - mean_f).
"""

import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from nsbi_common_utils import asymptotics
from nsbi_common_utils.trunct import trunct

CELL_KEYS = ["scale", "mu_true", "nu_true"]

_NAME_RE = re.compile(r"^FTS_std(?P<std>[0-9.]+)_df(?P<df>[0-9.]+|inf)$")

# Categorical slots 1-4 (validated palette) for the methods; the MC truth is drawn in neutral ink.
METHOD_STYLE = {
    "A":          {"color": "#2a78d6", "linestyle": "-",  "label": r"$C_A$ (wide focus)"},
    "B":          {"color": "#eb6834", "linestyle": "--", "label": r"$C_B$ (Gaussian product)"},
    "S":          {"color": "#8b5cd6", "linestyle": (0, (6, 1.5, 1, 1.5)), "label": r"$C_S$ (Asimov width)"},
    "Wilks":      {"color": "#2a78d6", "linestyle": "-",  "label": "Wilks"},
    "QR":         {"color": "#1baf7a", "linestyle": "-.", "label": "QR (same scale)"},
    "QR_nominal": {"color": "#eda100", "linestyle": ":",  "label": "QR (trained at scale 1)"},
}
MC_COLOR = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
# Ordinal single-hue ramp (light -> dark) for the focus df, and one marker per focus std.
DF_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
STD_MARKERS = ["o", "s", "^", "D"]


def parse_focus_name(name):
    """'FTS_std0.25_df10' -> (0.25, 10.0); 'FTS_std0.25_dfinf' -> (0.25, inf); anything else ->
    (nan, nan)."""
    m = _NAME_RE.match(name)
    if m is None:
        return np.nan, np.nan
    return float(m.group("std")), (np.inf if m.group("df") == "inf" else float(m.group("df")))


def asimov_column(name, sigma, point):
    """Per-toy column holding the C_S cutoff of statistic ``name`` at ``sigma``, evaluated at
    ``point`` = "hat" (mu_true, nu_hat(mu_true)) or "true" (the true parameters)."""
    return f"{name}_cs{sigma}sigma_{point}"


def _bootstrap_quantile_se(x, alphas, n_boot, rng):
    boot = x[rng.integers(0, len(x), size=(n_boot, len(x)))]
    return np.quantile(boot, alphas, axis=1).std(axis=1)


def summarize(toys, statistics_cfg, alpha_levels, qr_predict=None, n_boot=200, seed=0):
    """Per-cell comparison table.

    Parameters
    ----------
    toys : pandas.DataFrame
        Per-toy table (see module docstring).
    statistics_cfg : dict
        {name: focus kwargs for ``trunct`` or None (LRS)}.
    alpha_levels : list of dict
        [{"sigma": 1, "alpha": 0.6827}, ...] -- confidence levels (coverage probabilities).
    qr_predict : callable or None
        ``qr_predict(method, scale, name, sigma, mu, nu) -> array or None`` for method in
        {"QR", "QR_nominal"}; returns None when no model is available for that scale.
    n_boot : int
        Bootstrap resamples for the standard error of Q_MC (seeded per cell and statistic).
    seed : int

    Returns
    -------
    pandas.DataFrame
        One row per (scale, mu_true, nu_true, statistic, sigma, method) with columns n_toys,
        n_dropped, q_mc, se_mc, estimate, coverage, coverage_se, rho, a, std, df, alpha.
    """
    alphas = np.array([lvl["alpha"] for lvl in alpha_levels])
    focus = {name: (trunct(**cfg) if cfg is not None else None) for name, cfg in statistics_cfg.items()}
    moments = {name: asymptotics.focus_moments(f) for name, f in focus.items() if f is not None}
    qr_methods = ["QR", "QR_nominal"] if qr_predict is not None else []

    rows = []
    for (scale, mu0, nu), cell in toys.groupby(CELL_KEYS):
        log_je_true = float(cell["log_je_true"].iloc[0])
        for s_i, (name, f) in enumerate(focus.items()):
            ok = np.isfinite(cell[f"{name}_at_null"].to_numpy()) & np.isfinite(cell["log_je_hat"].to_numpy())
            x = cell[f"{name}_at_null"].to_numpy()[ok]
            log_je_hat = cell["log_je_hat"].to_numpy()[ok]
            nu_hat = cell["nu_hat_null"].to_numpy()[ok]
            n = len(x)
            if n == 0:
                continue
            rng = np.random.default_rng([seed, int(round(scale * 1e6)), int(round(mu0 * 1e6)),
                                         int(round((nu + 1e3) * 1e6)), s_i])
            q_mc = np.quantile(x, alphas)
            se_mc = _bootstrap_quantile_se(x, alphas, n_boot, rng)
            std, df = parse_focus_name(name)
            if f is None:
                rho = a = np.nan
            else:
                mean_f, var_f = moments[name]
                rho = np.exp(log_je_true) * var_f
                a = np.sqrt(np.exp(log_je_true)) * (mu0 - mean_f)

            for l_i, lvl in enumerate(alpha_levels):
                p = lvl["alpha"]
                estimates, cutoffs = {}, {}
                if f is None:
                    estimates["Wilks"] = asymptotics.wilks_cutoff(p)
                    cutoffs["Wilks"] = np.full(n, estimates["Wilks"])
                else:
                    log_f0 = f.logpdf(mu0)
                    estimates["A"] = asymptotics.fts_cutoff(p, log_je_true, log_f0)
                    cutoffs["A"] = asymptotics.fts_cutoff(p, log_je_hat, log_f0)
                    estimates["B"] = asymptotics.fts_cutoff_gaussian_product(p, log_je_true, mu0, mean_f, var_f)
                    cutoffs["B"] = asymptotics.fts_cutoff_gaussian_product(p, log_je_hat, mu0, mean_f, var_f)
                    col_hat, col_true = (asimov_column(name, lvl["sigma"], pt) for pt in ("hat", "true"))
                    if col_hat in cell and col_true in cell:
                        estimates["S"] = float(cell[col_true].iloc[0])
                        cutoffs["S"] = cell[col_hat].to_numpy()[ok]
                for method in qr_methods:
                    at_truth = qr_predict(method, scale, name, lvl["sigma"], np.array([mu0]), np.array([nu]))
                    if at_truth is None:
                        continue
                    estimates[method] = float(at_truth[0])
                    cutoffs[method] = qr_predict(method, scale, name, lvl["sigma"], np.full(n, mu0), nu_hat)

                for method, estimate in estimates.items():
                    coverage = float(np.mean(x <= cutoffs[method]))
                    rows.append({
                        "scale": scale, "mu_true": mu0, "nu_true": nu, "statistic": name,
                        "std": std, "df": df, "sigma": lvl["sigma"], "alpha": p, "method": method,
                        "n_toys": n, "n_dropped": len(cell) - n,
                        "q_mc": q_mc[l_i], "se_mc": se_mc[l_i], "estimate": estimate,
                        "coverage": coverage, "coverage_se": np.sqrt(p * (1 - p) / n),
                        "rho": rho, "a": a,
                    })
    return pd.DataFrame(rows)


def pool(summary, n_draws=20000, level=0.95, seed=0):
    """Pool the per-cell table over the (mu_true, nu_true) grid, per (scale, statistic, sigma,
    method): RelMSE = mean (estimate - Q_MC)^2 / mean Q_MC^2 (Q crosses zero, so only a pooled ratio
    is meaningful), its MC noise floor mean SE^2 / mean Q_MC^2 and the central ``level`` interval
    the RelMSE would have from MC noise alone if the method were exact (each cell's squared error
    is then SE^2 chi2_1), the RMSE in statistic units, the mean realised coverage minus nominal and
    its binomial standard error, and the mean rho."""
    rng = np.random.default_rng(seed)
    out = []
    keys = ["scale", "statistic", "std", "df", "sigma", "alpha", "method"]
    for key, g in summary.groupby(keys, dropna=False):
        q2 = np.mean(g["q_mc"] ** 2)
        se2 = g["se_mc"].to_numpy() ** 2
        null = (rng.chisquare(1, size=(n_draws, len(se2))) @ se2) / len(se2) / q2
        n_total = g["n_toys"].sum()
        p = g["alpha"].iloc[0]
        out.append({
            **dict(zip(keys, key)),
            "n_cells": len(g),
            "relmse": np.mean((g["estimate"] - g["q_mc"]) ** 2) / q2,
            "noise_floor": np.mean(se2) / q2,
            "noise_lo": np.quantile(null, (1 - level) / 2),
            "noise_hi": np.quantile(null, (1 + level) / 2),
            "rmse": np.sqrt(np.mean((g["estimate"] - g["q_mc"]) ** 2)),
            "coverage_error": np.average(g["coverage"], weights=g["n_toys"]) - p,
            "coverage_error_se": np.sqrt(p * (1 - p) / n_total),
            "rho": g["rho"].mean(),
        })
    return pd.DataFrame(out)


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor="black", labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _focus_legend(stds, dfs):
    handles = [Line2D([], [], color=DF_COLORS[i], linewidth=2, label=f"df = {'inf' if np.isinf(d) else int(d)}")
               for i, d in enumerate(dfs)]
    handles += [Line2D([], [], color=MUTED, marker=STD_MARKERS[i], linestyle="none", markersize=6,
                       label=f"std = {s:g}") for i, s in enumerate(stds)]
    return handles


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_regime(pooled, sigma, metric, path, methods=("A", "B", "S", "QR", "QR_nominal")):
    """One panel per method: ``metric`` ('relmse' or 'coverage_error') of every FTS statistic
    against rho, one line per statistic through its scales (colour = focus df, marker = focus
    std). RelMSE panels show each point's MC noise interval as a grey bar; coverage panels show
    +-2 binomial standard errors."""
    fts = pooled[(pooled["sigma"] == sigma) & pooled["statistic"].str.startswith("FTS")]
    methods = [m for m in methods if (fts["method"] == m).any()]
    stds = sorted(fts["std"].dropna().unique())
    dfs = sorted(fts["df"].dropna().unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(3.6 * len(methods), 3.4), sharey=True, squeeze=False)
    for ax, method in zip(axes[0], methods):
        for name, g in fts[fts["method"] == method].groupby("statistic"):
            g = g.sort_values("rho")
            color = DF_COLORS[dfs.index(g["df"].iloc[0])]
            marker = STD_MARKERS[stds.index(g["std"].iloc[0])]
            if metric == "relmse":
                ax.vlines(g["rho"], g["noise_lo"], g["noise_hi"], color=GRID, linewidth=3, zorder=1)
            else:
                ax.errorbar(g["rho"], g["coverage_error"], yerr=2 * g["coverage_error_se"], fmt="none",
                            ecolor=GRID, elinewidth=3, zorder=1)
            ax.plot(g["rho"], g[metric], color=color, marker=marker, markersize=5, linewidth=1.2,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=2)
        ax.set_xscale("log")
        if metric == "relmse":
            ax.set_yscale("log")
        else:
            ax.axhline(0, color=MUTED, linewidth=0.8, zorder=0)
        ax.set_title(METHOD_STYLE[method]["label"], fontsize=10)
        ax.set_xlabel(r"$\rho = J_e\,\mathrm{var}_f$", fontsize=9)
        _style_axis(ax)
    ylabel = "RelMSE vs. MC quantile" if metric == "relmse" else "realised coverage - nominal"
    axes[0][0].set_ylabel(f"{ylabel} ({sigma}$\\sigma$)", fontsize=9)
    fig.legend(handles=_focus_legend(stds, dfs), loc="upper center", ncol=len(stds) + len(dfs),
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    _save(fig, path)


def plot_cutoffs(summary, scale, nu, sigma, path, methods=("A", "B", "S", "QR", "QR_nominal")):
    """Small multiples (rows = focus std, columns = focus df) of the cutoff vs. mu_true at one
    scale and true nu: the MC quantile (+-1 bootstrap SE) and each method's estimate at the truth."""
    sel = summary[(summary["scale"] == scale) & np.isclose(summary["nu_true"], nu) & (summary["sigma"] == sigma)
                  & summary["statistic"].str.startswith("FTS")]
    if sel.empty:
        return
    stds = sorted(sel["std"].unique())
    dfs = sorted(sel["df"].unique())
    methods = [m for m in methods if (sel["method"] == m).any()]
    fig, axes = plt.subplots(len(stds), len(dfs), figsize=(2.9 * len(dfs), 2.3 * len(stds)),
                             sharex=True, squeeze=False)
    for r, std in enumerate(stds):
        for c, df in enumerate(dfs):
            ax = axes[r][c]
            cell = sel[(sel["std"] == std) & (sel["df"] == df)]
            mc = cell[cell["method"] == methods[0]].sort_values("mu_true")
            ax.fill_between(mc["mu_true"], mc["q_mc"] - mc["se_mc"], mc["q_mc"] + mc["se_mc"],
                            color=MC_COLOR, alpha=0.2, linewidth=0)
            ax.plot(mc["mu_true"], mc["q_mc"], color=MC_COLOR, linewidth=1.0, marker="o", markersize=3)
            # y-range from the MC band and every method except C_A, whose narrow-focus failures would
            # otherwise flatten the rest; a clipped C_A is flagged in the panel.
            lo = min((mc["q_mc"] - mc["se_mc"]).min(), cell.loc[cell["method"] != "A", "estimate"].min())
            hi = max((mc["q_mc"] + mc["se_mc"]).max(), cell.loc[cell["method"] != "A", "estimate"].max())
            pad = 0.15 * (hi - lo)
            for method in methods:
                m = cell[cell["method"] == method].sort_values("mu_true")
                style = METHOD_STYLE[method]
                ax.plot(m["mu_true"], m["estimate"], color=style["color"], linestyle=style["linestyle"], linewidth=1.5)
            ax.set_ylim(lo - pad, hi + pad)
            a_est = cell.loc[cell["method"] == "A", "estimate"]
            if ((a_est < lo - pad) | (a_est > hi + pad)).any():
                ax.text(0.03, 0.04, r"$C_A$ partly off-scale", transform=ax.transAxes, fontsize=7, color=MUTED)
            if r == 0:
                ax.set_title(f"df = {'inf' if np.isinf(df) else int(df)}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"std = {std:g}\ncutoff", fontsize=9)
            if r == len(stds) - 1:
                ax.set_xlabel(r"true $\mu$", fontsize=9)
            _style_axis(ax)
    handles = [Line2D([], [], color=MC_COLOR, marker="o", markersize=3, label=r"MC quantile ($\pm$1 SE)")]
    handles += [Line2D([], [], color=METHOD_STYLE[m]["color"], linestyle=METHOD_STYLE[m]["linestyle"],
                       linewidth=1.5, label=METHOD_STYLE[m]["label"]) for m in methods]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(f"FTS {sigma}$\\sigma$ cutoffs at scale {scale:g}, true $\\nu$ = {nu:g}", fontsize=10, y=1.06)
    fig.tight_layout()
    _save(fig, path)


def plot_lrs(pooled, path, methods=("Wilks", "QR", "QR_nominal")):
    """LRS: RelMSE (top, grey bars: its MC noise interval) and realised coverage - nominal (bottom)
    vs. scale, one column per level."""
    lrs = pooled[pooled["statistic"] == "LRS"]
    if lrs.empty:
        return
    sigmas = sorted(lrs["sigma"].unique())
    fig, axes = plt.subplots(2, len(sigmas), figsize=(3.8 * len(sigmas), 5.2), sharex=True, squeeze=False)
    for c, sigma in enumerate(sigmas):
        for method in methods:
            g = lrs[(lrs["sigma"] == sigma) & (lrs["method"] == method)].sort_values("scale")
            if g.empty:
                continue
            style = METHOD_STYLE[method]
            kw = dict(color=style["color"], linestyle=style["linestyle"], marker="o", markersize=4,
                      linewidth=1.5, label=style["label"])
            axes[0][c].vlines(g["scale"], g["noise_lo"], g["noise_hi"], color=GRID, linewidth=3, zorder=1)
            axes[0][c].plot(g["scale"], g["relmse"], **kw)
            axes[1][c].errorbar(g["scale"], g["coverage_error"], yerr=2 * g["coverage_error_se"], capsize=2, **kw)
        axes[0][c].set_yscale("log")
        axes[0][c].set_title(f"LRS, {sigma}$\\sigma$", fontsize=10)
        axes[1][c].axhline(0, color=MUTED, linewidth=0.8)
        axes[1][c].set_xscale("log")
        axes[1][c].set_xlabel("sample-size scale", fontsize=9)
        for ax in axes[:, c]:
            _style_axis(ax)
    axes[0][0].set_ylabel("RelMSE vs. MC quantile", fontsize=9)
    axes[1][0].set_ylabel("realised coverage - nominal", fontsize=9)
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def relmse_vs_n_table(pooled, stds=(0.25, 0.5, 1.0), method="A", nominal_rate=None):
    """The rows of ``pooled`` plotted by :func:`plot_relmse_vs_n`: FTS statistics with focus std in
    ``stds`` and the given ``method``, with the sample size n = nominal_rate * scale added (when
    ``nominal_rate`` is given), sorted by (sigma, std, df, scale)."""
    sel = pooled[pooled["statistic"].str.startswith("FTS") & (pooled["method"] == method)
                 & np.isin(pooled["std"], stds)].copy()
    if nominal_rate is not None:
        sel.insert(1, "n", nominal_rate * sel["scale"])
    cols = ["scale"] + (["n"] if nominal_rate is not None else []) + [
        "sigma", "alpha", "statistic", "std", "df", "method", "n_cells",
        "relmse", "noise_floor", "noise_lo", "noise_hi", "rmse", "rho"]
    return sel[cols].sort_values(["sigma", "std", "df", "scale"]).reset_index(drop=True)


def plot_relmse_vs_n(pooled, path, stds=(0.25, 0.5, 1.0), method="A", nominal_rate=None):
    """RelMSE of ``method``'s FTS cutoff against the MC quantile, mean (estimate - Q_MC)^2 /
    mean Q_MC^2 over the (mu, nu) grid, vs. sample size: rows = confidence level, columns = focus
    std, one line per focus df. Grey bars are the range each point would have from MC noise alone
    if the method were exact (noise_lo..noise_hi). x is n = nominal_rate * scale when
    ``nominal_rate`` is given, else the scale. Returns the plotted table (relmse_vs_n_table)."""
    table = relmse_vs_n_table(pooled, stds, method, nominal_rate)
    if table.empty:
        return table
    xcol = "n" if nominal_rate is not None else "scale"
    sigmas = sorted(table["sigma"].unique())
    stds = [s for s in stds if (table["std"] == s).any()]
    dfs = sorted(table["df"].unique())
    fig, axes = plt.subplots(len(sigmas), len(stds), figsize=(3.4 * len(stds), 2.9 * len(sigmas)),
                             sharex=True, sharey="row", squeeze=False)
    for r, sigma in enumerate(sigmas):
        for c, std in enumerate(stds):
            ax = axes[r][c]
            cell = table[(table["sigma"] == sigma) & (table["std"] == std)]
            for i, df in enumerate(dfs):
                g = cell[cell["df"] == df].sort_values(xcol)
                if g.empty:
                    continue
                ax.vlines(g[xcol], g["noise_lo"], g["noise_hi"], color=GRID, linewidth=3, zorder=1)
                ax.plot(g[xcol], g["relmse"], color=DF_COLORS[i], marker="o", markersize=4, linewidth=1.5,
                        markeredgecolor="white", markeredgewidth=0.6, zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            xs = sorted(cell[xcol].unique())
            ax.set_xticks(xs, [f"{x:.0f}" if x >= 10 else f"{x:g}" for x in xs], rotation=45)
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xlim(xs[0] / 1.25, xs[-1] * 1.25)
            if r == 0:
                ax.set_title(f"focus std = {std:g}", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"RelMSE vs. MC quantile ({sigma}$\\sigma$)", fontsize=9)
            if r == len(sigmas) - 1:
                ax.set_xlabel("sample size $n$" if nominal_rate is not None else "sample-size scale", fontsize=9)
            _style_axis(ax)
    handles = [Line2D([], [], color=DF_COLORS[i], marker="o", markersize=4, linewidth=1.5,
                      label=f"df = {'inf' if np.isinf(d) else int(d)}") for i, d in enumerate(dfs)]
    handles.append(Line2D([], [], color=GRID, linewidth=3, label="range from MC noise alone"))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.suptitle(f"{METHOD_STYLE[method]['label']} vs. Monte Carlo cutoff", fontsize=11, y=0.995)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.96))
    _save(fig, path)
    return table


def make_figures(summary, pooled, plots_dir, cutoff_scales, nu=0.0, nominal_rate=None):
    """All figures: regime maps (RelMSE and coverage vs. rho) per level, cutoff small multiples at
    each of ``cutoff_scales`` (those present) and true ``nu``, the LRS summary, and the C_A RelMSE
    vs. sample size (relmse_vs_n.pdf, with its plotted data in relmse_vs_n.csv)."""
    for sigma in sorted(pooled["sigma"].unique()):
        plot_regime(pooled, sigma, "relmse", os.path.join(plots_dir, f"regime_relmse_{sigma}sigma.pdf"))
        plot_regime(pooled, sigma, "coverage_error", os.path.join(plots_dir, f"regime_coverage_{sigma}sigma.pdf"))
        for scale in cutoff_scales:
            if (summary["scale"] == scale).any():
                plot_cutoffs(summary, scale, nu, sigma, os.path.join(plots_dir, f"cutoffs_k{scale:g}_{sigma}sigma.pdf"))
    plot_lrs(pooled, os.path.join(plots_dir, "lrs.pdf"))
    table = plot_relmse_vs_n(pooled, os.path.join(plots_dir, "relmse_vs_n.pdf"), nominal_rate=nominal_rate)
    table.to_csv(os.path.join(plots_dir, "relmse_vs_n.csv"), index=False)


# --- Construction studies: QR vs. asymptotic critical values ------------------------------------------

# Summary-file suffix of each construction-study method (see the examples' construction_study scripts).
CONSTRUCTION_METHODS = {"QR": "", "C_A": "_asymptotic", "C_B": "_asymptotic_product", "C_S": "_asymptotic_asimov"}
CONSTRUCTION_STYLE = {
    "QR":    METHOD_STYLE["QR"],
    "C_A":   METHOD_STYLE["A"],
    "C_B":   METHOD_STYLE["B"],
    "C_S":   METHOD_STYLE["S"],
    "Wilks": METHOD_STYLE["Wilks"],
}
_SUMMARY_RE = re.compile(r"^(?P<stem>.+?)(?P<method>_asymptotic_product|_asymptotic_asimov|_asymptotic)?(?:_x(?P<scale>[0-9.eE+-]+))?\.csv$")


def discover_construction_summaries(summary_path):
    """[(method, scale, path)] for every construction summary next to ``summary_path`` (the QR run's
    configured summary file): QR, "_asymptotic" (C_A), "_asymptotic_product" (C_B) and
    "_asymptotic_asimov" (C_S), each at yield scale 1 or "_x{k}"."""
    directory, base = os.path.split(summary_path)
    stem = os.path.splitext(base)[0]
    found = []
    for fname in sorted(os.listdir(directory)):
        m = _SUMMARY_RE.match(fname)
        if m is None or m.group("stem") != stem:
            continue
        method = {None: "QR", "_asymptotic": "C_A", "_asymptotic_product": "C_B",
                  "_asymptotic_asimov": "C_S"}[m.group("method")]
        found.append((method, float(m.group("scale") or 1.0), os.path.join(directory, fname)))
    return found


def compare_construction(entries, nuisance_col, statistic_names, alpha_levels):
    """Long table of construction-study summaries: one row per (scale, mu_true, nuisance, statistic,
    sigma, method) with n_toys, coverage (+ binomial standard error), average length, length
    quartiles and the rate of empty intervals. For LRS the asymptotic methods coincide (Wilks), so their
    rows are reported once per scale, as method "Wilks" (from C_A, else C_B, else C_S)."""
    rows = []
    wilks_source = {}
    for method, scale, _ in entries:
        if method != "QR":
            wilks_source.setdefault(scale, [])
            wilks_source[scale].append(method)
    wilks_source = {k: min(v, key=["C_A", "C_B", "C_S"].index) for k, v in wilks_source.items()}
    for method, scale, path in entries:
        summary = pd.read_csv(path)
        for name in statistic_names:
            if name == "LRS" and method != "QR" and method != wilks_source[scale]:
                continue
            std, df = parse_focus_name(name)
            label = "Wilks" if (name == "LRS" and method != "QR") else method
            for lvl in alpha_levels:
                prefix = f"{name}_{lvl['sigma']}sigma"
                if f"{prefix}_coverage" not in summary:
                    continue
                p = lvl["alpha"]
                block = pd.DataFrame({
                    "scale": scale, "mu_true": summary["mu_true"], "nuisance": summary[nuisance_col],
                    "statistic": name, "std": std, "df": df, "sigma": lvl["sigma"], "alpha": p,
                    "method": label, "n_toys": summary["n_toys"],
                    "coverage": summary[f"{prefix}_coverage"],
                    "coverage_se": np.sqrt(p * (1 - p) / summary["n_toys"]),
                    "avg_length": summary[f"{prefix}_avg_length"],
                    "length_q25": summary[f"{prefix}_length_q25"],
                    "length_q50": summary[f"{prefix}_length_q50"],
                    "length_q75": summary[f"{prefix}_length_q75"],
                    "nan_rate": summary[f"{prefix}_nan_rate"],
                })
                rows.append(block)
    return pd.concat(rows, ignore_index=True)


def _construction_legend(fig, methods, extra=()):
    handles = [Line2D([], [], color=CONSTRUCTION_STYLE[m]["color"], linestyle=CONSTRUCTION_STYLE[m]["linestyle"],
                      linewidth=1.5, marker="o", markersize=4, label=CONSTRUCTION_STYLE[m]["label"]) for m in methods]
    fig.legend(handles=handles + list(extra), loc="upper center", ncol=len(handles) + len(extra), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 1.03))


def plot_construction_vs_mu(table, scale, nuisance, sigma, metric, path, nuisance_label="nuisance"):
    """Small multiples (rows = focus std, columns = focus df) of ``metric`` ('coverage' or
    'avg_length') against the true mu, at one scale and true nuisance value, one line per method.
    Coverage panels show the nominal level with a +-2 binomial-SE band."""
    sel = table[(table["scale"] == scale) & np.isclose(table["nuisance"], nuisance) & (table["sigma"] == sigma)
                & table["statistic"].str.startswith("FTS")]
    if sel.empty:
        return
    stds, dfs = sorted(sel["std"].unique()), sorted(sel["df"].unique())
    methods = [m for m in ("QR", "C_A", "C_B", "C_S") if (sel["method"] == m).any()]
    fig, axes = plt.subplots(len(stds), len(dfs), figsize=(2.9 * len(dfs), 2.3 * len(stds)),
                             sharex=True, sharey=(metric == "coverage"), squeeze=False)
    for r, std in enumerate(stds):
        for c, df in enumerate(dfs):
            ax = axes[r][c]
            cell = sel[(sel["std"] == std) & (sel["df"] == df)]
            if metric == "coverage":
                ref = cell.sort_values("mu_true").drop_duplicates("mu_true")
                ax.fill_between(ref["mu_true"], ref["alpha"] - 2 * ref["coverage_se"], ref["alpha"] + 2 * ref["coverage_se"],
                                color=GRID, linewidth=0)
                ax.axhline(ref["alpha"].iloc[0], color=MUTED, linewidth=0.8)
            for method in methods:
                m = cell[cell["method"] == method].sort_values("mu_true")
                style = CONSTRUCTION_STYLE[method]
                ax.plot(m["mu_true"], m[metric], color=style["color"], linestyle=style["linestyle"], linewidth=1.5,
                        marker="o", markersize=3)
            if r == 0:
                ax.set_title(f"df = {'inf' if np.isinf(df) else int(df)}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"std = {std:g}\n{'coverage' if metric == 'coverage' else 'mean CI length'}", fontsize=9)
            if r == len(stds) - 1:
                ax.set_xlabel(r"true $\mu$", fontsize=9)
            _style_axis(ax)
    _construction_legend(fig, methods)
    what = "coverage" if metric == "coverage" else "mean interval length"
    fig.suptitle(f"FTS {sigma}$\\sigma$ {what} at scale {scale:g}, true {nuisance_label} = {nuisance:g}",
                 fontsize=10, y=1.06)
    fig.tight_layout()
    _save(fig, path)


def plot_construction_vs_scale(table, sigma, metric, path):
    """Small multiples (rows = focus std, columns = focus df) of ``metric`` ('coverage' or
    'avg_length'), averaged over the (mu, nuisance) grid, against the sample-size scale, one line per
    method. Coverage panels show the nominal level with a +-2 binomial-SE band for the pooled
    coverage."""
    sel = table[(table["sigma"] == sigma) & table["statistic"].str.startswith("FTS")]
    if sel.empty:
        return
    pooled = sel.groupby(["statistic", "std", "df", "method", "scale"]).agg(
        value=(metric, "mean"), alpha=("alpha", "first"), n=("n_toys", "sum")).reset_index()
    stds, dfs = sorted(pooled["std"].unique()), sorted(pooled["df"].unique())
    methods = [m for m in ("QR", "C_A", "C_B", "C_S") if (pooled["method"] == m).any()]
    fig, axes = plt.subplots(len(stds), len(dfs), figsize=(2.9 * len(dfs), 2.3 * len(stds)),
                             sharex=True, sharey=(metric == "coverage"), squeeze=False)
    for r, std in enumerate(stds):
        for c, df in enumerate(dfs):
            ax = axes[r][c]
            cell = pooled[(pooled["std"] == std) & (pooled["df"] == df)]
            if metric == "coverage":
                ref = cell.sort_values("scale").drop_duplicates("scale")
                se = np.sqrt(ref["alpha"] * (1 - ref["alpha"]) / ref["n"])
                ax.fill_between(ref["scale"], ref["alpha"] - 2 * se, ref["alpha"] + 2 * se, color=GRID, linewidth=0)
                ax.axhline(ref["alpha"].iloc[0], color=MUTED, linewidth=0.8)
            for method in methods:
                m = cell[cell["method"] == method].sort_values("scale")
                style = CONSTRUCTION_STYLE[method]
                ax.plot(m["scale"], m["value"], color=style["color"], linestyle=style["linestyle"], linewidth=1.5,
                        marker="o", markersize=4)
            ax.set_xscale("log")
            if metric != "coverage":
                ax.set_yscale("log")
            if r == 0:
                ax.set_title(f"df = {'inf' if np.isinf(df) else int(df)}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"std = {std:g}\n{'mean coverage' if metric == 'coverage' else 'mean CI length'}", fontsize=9)
            if r == len(stds) - 1:
                ax.set_xlabel("sample-size scale", fontsize=9)
            _style_axis(ax)
    _construction_legend(fig, methods)
    what = "coverage" if metric == "coverage" else "mean interval length"
    fig.suptitle(f"FTS {sigma}$\\sigma$ {what} (mean over the true grid) vs. sample size", fontsize=10, y=1.06)
    fig.tight_layout()
    _save(fig, path)


def plot_construction_lrs(table, path):
    """LRS: mean coverage (top) and mean interval length (bottom) over the true grid vs. scale, one
    column per level, Wilks vs. QR."""
    lrs = table[table["statistic"] == "LRS"]
    if lrs.empty:
        return
    sigmas = sorted(lrs["sigma"].unique())
    fig, axes = plt.subplots(2, len(sigmas), figsize=(3.8 * len(sigmas), 5.2), sharex=True, squeeze=False)
    for c, sigma in enumerate(sigmas):
        g = lrs[lrs["sigma"] == sigma].groupby(["method", "scale"]).agg(
            coverage=("coverage", "mean"), avg_length=("avg_length", "mean"), alpha=("alpha", "first")).reset_index()
        for method in ("QR", "Wilks"):
            m = g[g["method"] == method].sort_values("scale")
            if m.empty:
                continue
            style = CONSTRUCTION_STYLE[method]
            kw = dict(color=style["color"], linestyle=style["linestyle"], marker="o", markersize=4, linewidth=1.5,
                      label=style["label"])
            axes[0][c].plot(m["scale"], m["coverage"], **kw)
            axes[1][c].plot(m["scale"], m["avg_length"], **kw)
        axes[0][c].axhline(g["alpha"].iloc[0], color=MUTED, linewidth=0.8)
        axes[0][c].set_title(f"LRS, {sigma}$\\sigma$", fontsize=10)
        axes[1][c].set_xscale("log")
        axes[1][c].set_yscale("log")
        axes[1][c].set_xlabel("sample-size scale", fontsize=9)
        for ax in axes[:, c]:
            _style_axis(ax)
    axes[0][0].set_ylabel("mean coverage", fontsize=9)
    axes[1][0].set_ylabel("mean CI length", fontsize=9)
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def make_construction_figures(table, plots_dir, nominal_nuisance=0.0, nuisance_label="nuisance"):
    """All construction-comparison figures: per scale, coverage and length vs. mu (at the nominal
    nuisance); coverage and length vs. scale; and the LRS summary."""
    for sigma in sorted(table["sigma"].unique()):
        for scale in sorted(table["scale"].unique()):
            for metric, tag in (("coverage", "coverage"), ("avg_length", "length")):
                plot_construction_vs_mu(table, scale, nominal_nuisance, sigma, metric,
                                        os.path.join(plots_dir, f"{tag}_k{scale:g}_{sigma}sigma.pdf"), nuisance_label)
        for metric, tag in (("coverage", "coverage"), ("avg_length", "length")):
            plot_construction_vs_scale(table, sigma, metric, os.path.join(plots_dir, f"{tag}_vs_scale_{sigma}sigma.pdf"))
    plot_construction_lrs(table, os.path.join(plots_dir, "lrs.pdf"))
