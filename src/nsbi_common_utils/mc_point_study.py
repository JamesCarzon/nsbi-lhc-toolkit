"""How many plain Monte Carlo toys at one parameter point are needed before the empirical quantile is a
more accurate cutoff than the asymptotic formula (Wilks for LRS, C_S for FTS)?

Example-agnostic part of the examples' ``scripts/mc_point_vs_asymptotic.py``. Given N toys of every
statistic at one point (from several parts, one per host):

* ``mc_error_curve``: for m on a log grid, R = min(max_reps, N // m) disjoint subsamples of m toys; each
  subsample's empirical alpha-quantile is scored against the alpha-quantile of the other N - m toys (an
  independent reference, as large as possible). MSE_MC(m) = mean (q_m - Q_ref)^2 - var_ref, where var_ref
  (the reference's own quantile noise, bootstrapped on the full sample and scaled by N / (N - m)) is
  subtracted so the curve estimates the subsample's error alone. Band: bootstrap over the R subsamples.
* ``asymptotic_error``: bias^2 = (C - Q_N)^2 - var_N of the asymptotic cutoff C against the quantile of all
  N toys, with a bootstrap band; "resolved" when the band excludes 0.
* ``crossover``: MSE_MC(m) = a / m fitted (the empirical-quantile law alpha (1 - alpha) / (m f(q)^2)), and
  m* = a / bias^2 with the interval from the bias^2 band (a lower bound when bias^2 is unresolved); also the
  first grid m from which the measured MSE_MC stays below bias^2, as a model-free check.

Errors are relative, (estimate - Q)^2 / Q^2 with Q the quantile of all N toys; at a single point this only
rescales the absolute MSE, so m* is the same in either unit.
"""

import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from nsbi_common_utils.cutoff_comparison import MC_COLOR, MUTED, _style_axis, _save, _bootstrap_quantile_se

MC_STYLE = {"color": "#2a78d6", "marker": "o"}


def m_grid(cfg):
    """{min, max, num} -> sorted unique integer subsample sizes, log-spaced."""
    return sorted({int(round(m)) for m in np.logspace(np.log10(cfg["min"]), np.log10(cfg["max"]), cfg["num"])})


def load_parts(mc_dir, cell_cols, point):
    """All ``mc_point_*.csv`` parts in mc_dir, concatenated (sample_index is per part, so rows are keyed by
    (part, sample_index)); checks that every row was thrown at ``point`` ({cell col: value})."""
    paths = sorted(p for p in glob.glob(os.path.join(mc_dir, "mc_point_*.csv"))
                   if not os.path.basename(p).startswith(("mc_point_crossover", "mc_point_curves")))
    if not paths:
        raise FileNotFoundError(f"No mc_point_*.csv in {mc_dir}; run the mc stage first.")
    frames = []
    for p in paths:
        part = os.path.splitext(os.path.basename(p))[0][len("mc_point_"):]
        frames.append(pd.read_csv(p).drop_duplicates("sample_index").assign(part=part))
    mc = pd.concat(frames, ignore_index=True)
    for col, value in point.items():
        if not np.allclose(mc[col].to_numpy(dtype=float), value):
            raise ValueError(f"{mc_dir}: rows with {col} != {value} (parts from a different point?).")
    return mc


def _quantile_var(x, alpha, n_boot, rng):
    return float(_bootstrap_quantile_se(x, np.array([alpha]), n_boot, rng)[0]) ** 2


def mc_error_curve(x, alpha, sizes, n_boot=500, max_reps=500, seed=0):
    """Rows (m, n_reps, mse, mse_lo, mse_hi, var_ref), relative to Q_N^2; see the module docstring."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    n = len(x)
    q_all = np.quantile(x, alpha)
    var_full = _quantile_var(x, alpha, n_boot, rng)
    rows = []
    for m in sizes:
        reps = min(max_reps, n // m)
        if reps < 2 or m >= n:
            continue
        perm = rng.permutation(n)
        sq = np.empty(reps)
        mask = np.ones(n, dtype=bool)
        for r in range(reps):
            idx = perm[r * m:(r + 1) * m]
            mask[idx] = False
            sq[r] = (np.quantile(x[idx], alpha) - np.quantile(x[mask], alpha)) ** 2
            mask[idx] = True
        var_ref = var_full * n / (n - m)
        boot = rng.choice(sq, size=(n_boot, reps), replace=True).mean(axis=1)
        rows.append({"m": m, "n_reps": reps, "mse": (sq.mean() - var_ref) / q_all ** 2,
                     "mse_lo": (np.quantile(boot, 0.16) - var_ref) / q_all ** 2,
                     "mse_hi": (np.quantile(boot, 0.84) - var_ref) / q_all ** 2, "var_ref": var_ref / q_all ** 2})
    return pd.DataFrame(rows)


def asymptotic_error(x, alpha, cutoff, n_boot=500, seed=0):
    """(Q_N, bias2, bias2_lo, bias2_hi, var_N), relative to Q_N^2: the asymptotic cutoff's squared error
    with the reference's own noise removed, and a 95% bootstrap band."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, alpha)
    var_n = _quantile_var(x, alpha, n_boot, rng)
    boot_q = np.array([np.quantile(rng.choice(x, size=len(x), replace=True), alpha) for _ in range(n_boot)])
    boot = (cutoff - boot_q) ** 2 - var_n
    return q, ((cutoff - q) ** 2 - var_n) / q ** 2, np.quantile(boot, 0.025) / q ** 2, \
        np.quantile(boot, 0.975) / q ** 2, var_n / q ** 2


def crossover(curve, bias2, bias2_lo, bias2_hi):
    """a (MSE_MC = a / m fitted on the points with MSE_MC > 0, geometric mean of m * MSE_MC), m* = a / bias2
    and its interval [a / bias2_hi, a / bias2_lo] (inf when bias2_lo <= 0: then only m* > a / bias2_hi is
    known), and the first grid m from which the measured MSE_MC stays below bias2."""
    pos = curve[curve["mse"] > 0]
    a = float(np.exp(np.mean(np.log(pos["m"] * pos["mse"])))) if len(pos) else np.nan
    resolved = bias2_lo > 0
    m_star = a / bias2 if bias2 > 0 else np.inf
    m_lo = a / bias2_hi if bias2_hi > 0 else np.inf
    m_hi = a / bias2_lo if resolved else np.inf
    below = (curve["mse"] < bias2).to_numpy()
    first = np.nan
    if len(below) and below[-1]:
        k = len(below) - 1
        while k > 0 and below[k - 1]:
            k -= 1
        first = float(curve["m"].iloc[k])
    return {"a": a, "resolved": bool(resolved), "m_star": m_star, "m_star_lo": m_lo, "m_star_hi": m_hi,
            "first_grid_m_below": first}


def analyse(mc, statistic_names, alpha_levels, asymptotic, sizes, n_boot=500, seed=0):
    """Per (statistic, level): the MC error curve and the crossover summary. ``asymptotic``: {"Wilks"|"C_S":
    {statistic: {alpha: array of length 1}}} as returned by the examples' asymptotic_estimates."""
    curves, summary = [], []
    for s_i, name in enumerate(statistic_names):
        x = mc[f"{name}_value"].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        method = next(m for m, est in asymptotic.items() if name in est)
        for l_i, lvl in enumerate(alpha_levels):
            alpha = float(lvl["alpha"])
            cutoff = float(np.atleast_1d(asymptotic[method][name][alpha])[0])
            curve = mc_error_curve(x, alpha, sizes, n_boot, seed=seed * 1000 + s_i * 10 + l_i)
            q, b2, b2_lo, b2_hi, var_n = asymptotic_error(x, alpha, cutoff, n_boot, seed=seed * 1000 + s_i * 10 + l_i)
            curves.append(curve.assign(statistic=name, sigma=lvl["sigma"], alpha=alpha))
            summary.append({"statistic": name, "sigma": lvl["sigma"], "alpha": alpha, "method": method, "n_toys": len(x),
                            "q_ref": q, "cutoff": cutoff, "bias2": b2, "bias2_lo": b2_lo, "bias2_hi": b2_hi,
                            "var_ref_all": var_n, **crossover(curve, b2, b2_lo, b2_hi)})
    return pd.concat(curves, ignore_index=True), pd.DataFrame(summary)


def _fmt_m(m):
    if not np.isfinite(m):
        return "∞"
    return f"{m / 1e6:.1f}M" if m >= 1e6 else f"{m / 1e3:.1f}k" if m >= 1e3 else f"{m:.0f}"


def plot_crossover(curves, summary, statistic_names, alpha_levels, path, title):
    """Rows = statistics, columns = levels: MC relative MSE vs. toys at the point (with its 68% band and the
    fitted a / m), the asymptotic cutoff's bias^2 (95% band), the reference-noise limit, and m*."""
    from nsbi_common_utils.qr_size_study import ASYMPTOTIC_STYLE
    nrows, ncols = len(statistic_names), len(alpha_levels)
    with plt.style.context("default"):
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.1 * nrows), squeeze=False)
        handles = {}
        for r, name in enumerate(statistic_names):
            for c, lvl in enumerate(alpha_levels):
                ax = axes[r, c]
                _style_axis(ax)
                cv = curves[(curves["statistic"] == name) & (curves["sigma"] == lvl["sigma"])].sort_values("m")
                sm = summary[(summary["statistic"] == name) & (summary["sigma"] == lvl["sigma"])].iloc[0]
                st = ASYMPTOTIC_STYLE.get(sm["method"], {"color": MUTED, "linestyle": "--"})
                m = cv["m"].to_numpy(dtype=float)
                limit = float(cv["var_ref"].max()) if len(cv) else sm["var_ref_all"]
                pos = cv["mse"] > 0
                vals = np.concatenate([cv.loc[pos, "mse"], [sm["bias2_hi"], limit]])
                vals = vals[np.isfinite(vals) & (vals > 0)]
                lo, hi = vals.min() / 4, vals.max() * 4
                xs = np.array([m.min() / 1.5, max(m.max() * 1.5, sm["m_star"] * 1.5 if np.isfinite(sm["m_star"]) else 0)])
                # Below the reference's own quantile noise nothing is resolvable.
                ax.axhspan(lo, limit, color=MC_COLOR, alpha=0.12, linewidth=0)
                handles["limit"] = Patch(color=MC_COLOR, alpha=0.12, label="reference noise (resolution limit)")
                ax.errorbar(m[pos], cv.loc[pos, "mse"], yerr=[np.clip(cv.loc[pos, "mse"] - cv.loc[pos, "mse_lo"], 0, None),
                            cv.loc[pos, "mse_hi"] - cv.loc[pos, "mse"]], color=MC_STYLE["color"], marker="o",
                            markersize=3.5, linewidth=0, elinewidth=1.0, capsize=0)
                handles["mc"] = Line2D([], [], color=MC_STYLE["color"], marker="o", markersize=3.5, linewidth=0,
                                       label="plain MC, empirical quantile (68% band)")
                if np.isfinite(sm["a"]):
                    grid = np.geomspace(*xs, 50)
                    ax.plot(grid, sm["a"] / grid, color=MC_STYLE["color"], linestyle=":", linewidth=1.2)
                    handles["fit"] = Line2D([], [], color=MC_STYLE["color"], linestyle=":", linewidth=1.2,
                                            label="fit: MSE = a / m")
                label = {"Wilks": "Wilks", "C_S": r"$C_S$ (Asimov width)"}.get(sm["method"], sm["method"])
                if sm["resolved"]:
                    ax.axhspan(sm["bias2_lo"], sm["bias2_hi"], color=st["color"], alpha=0.12, linewidth=0)
                    ax.axhline(sm["bias2"], color=st["color"], linestyle=st["linestyle"], linewidth=1.4)
                    if np.isfinite(sm["m_star"]):
                        ax.axvline(sm["m_star"], color=MUTED, linewidth=0.8)
                    text = (f"$m^*$ ≈ {_fmt_m(sm['m_star'])}  [{_fmt_m(sm['m_star_lo'])}, {_fmt_m(sm['m_star_hi'])}]")
                else:
                    # bias^2 not distinguishable from 0: only its upper bound, so only a lower bound on m*.
                    ax.axhline(max(sm["bias2_hi"], lo * 1.01), color=st["color"], linestyle=st["linestyle"],
                               linewidth=1.4, alpha=0.6)
                    text = f"bias unresolved: $m^*$ > {_fmt_m(sm['m_star_lo'])}"
                handles[sm["method"]] = Line2D([], [], color=st["color"], linestyle=st["linestyle"], linewidth=1.4,
                                               label=f"{label}: squared bias (95% band)")
                ax.text(0.97, 0.94, text, transform=ax.transAxes, ha="right", va="top", fontsize=8)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlim(*xs)
                ax.set_ylim(lo, hi)
                ax.set_title(f"{name}, {lvl['sigma']}$\\sigma$", fontsize=9)
                if c == 0:
                    ax.set_ylabel("relative MSE", fontsize=8)
                if r == nrows - 1:
                    ax.set_xlabel("MC toys at the point", fontsize=8)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_figheight()))
        fig.legend(handles=list(handles.values()), loc="upper center", ncol=3, fontsize=8, frameon=False,
                   bbox_to_anchor=(0.5, 1 - 0.38 / fig.get_figheight()))
        _save(fig, path)


def run_plot(mc_cfg, mc, statistic_names, alpha_levels, asymptotic, point_label, title, logger):
    """The plot stage: curves and crossover tables (CSV) and the figure."""
    out = mc_cfg["output"]
    names = [n for n in statistic_names if n in (mc_cfg.get("statistics") or statistic_names)]
    curves, summary = analyse(mc, names, alpha_levels, asymptotic, m_grid(mc_cfg["m_grid"]),
                              mc_cfg.get("n_boot", 500), mc_cfg.get("seed", 0))
    os.makedirs(out["mc_dir"], exist_ok=True)
    curves.to_csv(os.path.join(out["mc_dir"], "mc_point_curves.csv"), index=False)
    summary.to_csv(os.path.join(out["mc_dir"], "mc_point_crossover.csv"), index=False)
    logger.info(f"{len(mc)} toys at {point_label} from {mc['part'].nunique()} part(s); crossover summary:\n"
                + summary[["statistic", "sigma", "method", "bias2", "bias2_lo", "a", "m_star", "m_star_lo", "m_star_hi",
                           "first_grid_m_below"]].to_string(index=False))
    path = os.path.join(out["plots_dir"], "mc_point_crossover.pdf")
    plot_crossover(curves, summary, names, alpha_levels, path,
                   f"{title} at {point_label}: plain MC vs. asymptotic cutoff ({len(mc):,} toys)")
    logger.info(f"Saved {path}")
    return curves, summary
