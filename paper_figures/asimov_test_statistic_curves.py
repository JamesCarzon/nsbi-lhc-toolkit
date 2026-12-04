"""Asimov test-statistic curves for the FAIR Universe (Higgs) example, in the style of
higgs_example_constructions_labeled.png (see paper_style.py).

One 3x3 figure per statistic (LRS, FTS narrow, FTS wide): columns are the true mu* in {0.5, 1, 2},
rows the true TES pull (-1 / 0 / 1), labelled as the energy scale alpha_TES* = 1 + 0.002 * pull
(the TES Up/Dn templates are built at tes = 1.002 / 0.998, config.pipeline.yaml). Each panel shows the statistic of the
Asimov data at (mu*, TES*) against the tested mu_0, its 68% and 95% cutoffs (Wilks for the LRS, C_S
at the Asimov restricted MLE for the FTS, as in scripts/asymptotic/construction_study.py), and the
resulting 68% / 95% intervals below the axes.

Stages: `--stage compute` (needs the fair2 environment and the FAIR workspace) writes
output/asimov_curves.npz; `--stage plot` draws from it. Default: both.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAIR_DIR = os.path.join(HERE, "..", "examples", "FAIR_universe_Higgs_tautau")

import numpy as np

MU_TRUE = [0.5, 1.0, 2.0]
TES_TRUE = [-1.0, 0.0, 1.0]  # pulls
ALPHA_PER_PULL = 0.002  # one TES pull = 0.2% energy scale
LEVELS = {"68": 0.6827, "95": 0.9545}
STATISTICS = {"LRS": "LRS", "FTS_narrow": "FTS_std0.5_df5", "FTS_wide": "FTS_std1.0_df5"}
TITLES = {"LRS": "Likelihood ratio statistic (LRS)",
          "FTS_narrow": "Focused test statistic (FTS), narrow focus",
          "FTS_wide": "Focused test statistic (FTS), wide focus"}


def compute(path):
    os.chdir(FAIR_DIR)
    sys.path[:0] = [os.path.join(FAIR_DIR, "scripts"), os.path.join(FAIR_DIR, "scripts", "quantile_regression")]
    from nsbi_common_utils import asymptotics
    from toy_study import build_model, load_config, load_statistics_config, load_scan_bounds
    from train_quantile_regression import _build_statistics

    cfg = load_config("config.pipeline.yaml")["construction_study"]
    ts = cfg["test_statistics"]
    grid = np.linspace(ts["scan_range"][0], ts["scan_range"][1], ts["scan_size"])
    statistics_cfg = load_statistics_config(ts)
    statistics_cfg = {key: statistics_cfg[name] for key, name in STATISTICS.items()}
    statistics = _build_statistics(statistics_cfg)
    bounds = load_scan_bounds(cfg)
    model = build_model(cfg["histogram_fit_config"], cfg["measurement"])

    out = {"grid": grid, "mu_true": np.array(MU_TRUE), "tes_true": np.array(TES_TRUE)}
    for key, focus in statistics_cfg.items():
        if focus is not None:
            for k, v in focus.items():
                out[f"focus_{key}_{k}"] = float(v)
    for i, tes in enumerate(TES_TRUE):
        for j, mu in enumerate(MU_TRUE):
            theta = np.array(model["init_values"], dtype=float, copy=True)
            theta[model["idx_mu"]] = mu
            theta[model["idx_tes"]] = tes
            model["model"].set_observed_data(expected_hist=model["model"]._get_expected_hist(theta))
            points, values, rmle = model["inference"].perform_multi_profile_scan(
                parameter_name="mu_htautau", grid=grid, fit_strategy=cfg.get("fit_strategy", 2),
                freeze_params=cfg.get("freeze_params", []), statistics=statistics, return_rmle=True,
                bounds=bounds)
            theta_hat = np.column_stack([rmle[name] for name in model["list_params"]])
            crit = asymptotics.fts_cutoffs_asimov(model["model"], theta_hat, grid, statistics,
                                                  list(LEVELS.values()), model["idx_mu"], bounds=bounds)
            for key in STATISTICS:
                out[f"{key}_T_{i}{j}"] = np.asarray(values[key])
                for lvl, a in LEVELS.items():
                    out[f"{key}_C{lvl}_{i}{j}"] = np.asarray(crit[a][key])
            print(f"done mu*={mu:g}, TES*={tes:g}", flush=True)
    np.savez(path, **out)


def _interval(grid, T, C):
    accepted = T <= C
    if not accepted.any():
        return None
    return grid[accepted].min(), grid[accepted].max()


def plot(path, out_dir, xlim=(-1.0, 4.0)):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import paper_style

    paper_style.apply()
    d = np.load(path)
    grid = d["grid"]
    in_x = (grid >= xlim[0]) & (grid <= xlim[1])
    color68, color95 = "dimgray", "#e3e3e3"
    for key in STATISTICS:
        color = paper_style.LRS_COLOR if key == "LRS" else paper_style.FTS_COLOR
        ylabel = r"$\lambda(\mathcal{D};\mu_0)$" if key == "LRS" else r"$\lambda_f(\mathcal{D};\mu_0)$"
        T_all = np.concatenate([d[f"{key}_T_{i}{j}"][in_x] for i in range(3) for j in range(3)])
        C_all = np.concatenate([d[f"{key}_C{lvl}_{i}{j}"][in_x] for lvl in LEVELS for i in range(3) for j in range(3)])
        if key == "LRS":
            ylim = (0.0, 6.0)
        else:
            lo = min(T_all.min(), C_all.min())
            hi = C_all.max()
            pad = 0.15 * (hi - lo)
            ylim = (lo - 0.05 * (hi - lo), hi + 2.2 * pad)

        fig, axes = plt.subplots(3, 3, figsize=(15, 12.6))
        for i, tes in enumerate(d["tes_true"]):
            for j, mu in enumerate(d["mu_true"]):
                ax = axes[i, j]
                T = d[f"{key}_T_{i}{j}"]
                C68, C95 = d[f"{key}_C68_{i}{j}"], d[f"{key}_C95_{i}{j}"]
                ax.plot(grid, C95, color=color95, lw=4, zorder=1)
                ax.plot(grid, C68, color=color68, lw=4, zorder=1)
                ax.plot(grid, T, color=color, lw=4, zorder=3)
                ax.axvline(mu, color="red", ls=(0, (3, 1.5)), lw=3.5, zorder=2)
                if key != "LRS":
                    loc = float(d[f"focus_{key}_mu"])
                    std = 0.5 if key == "FTS_narrow" else 1.0
                    for x in (loc - std, loc + std):
                        ax.axvline(x, color="red", alpha=0.5, ls=(0, (3, 1.5)), lw=3, zorder=2)
                    y_arrow = ylim[1] - 0.09 * (ylim[1] - ylim[0])
                    ax.annotate("", xy=(loc - std, y_arrow), xytext=(loc + std, y_arrow),
                                arrowprops=dict(arrowstyle="<->", color="red", lw=2, mutation_scale=18))
                    ax.plot(loc, y_arrow, "o", color="red", ms=11, zorder=4)
                ax.plot(mu, ylim[0], marker="*", ms=22, mfc="white", mec="red", mew=1.3, zorder=5, clip_on=False)
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                if i == 0 and j == 0 and key == "LRS":
                    ax.text(xlim[1] - 0.05, 4.05, r"95\%", color="darkgray", ha="right", va="bottom", fontsize=20)
                    ax.text(xlim[1] - 0.05, 1.05, r"68\%", color="black", ha="right", va="bottom", fontsize=20)

                # Intervals hanging below the axes: dotted drop lines and a bracket bar per level.
                bar_y = {"68": -0.29, "95": -0.355}
                for lvl, alpha_line, lw in (("95", 0.3, 3), ("68", 1.0, 3.5)):
                    ci = _interval(grid, T, d[f"{key}_C{lvl}_{i}{j}"])
                    if ci is None:
                        continue
                    lo_ci, hi_ci = ci
                    for x in ci:
                        if xlim[0] <= x <= xlim[1]:
                            ax.plot([x, x], [0.0, bar_y[lvl]], transform=ax.get_xaxis_transform(),
                                    color=color, alpha=alpha_line, ls=":", lw=lw, clip_on=False, zorder=4)
                    a, b = max(lo_ci, xlim[0]), min(hi_ci, xlim[1])
                    ax.add_patch(Rectangle((a, bar_y[lvl] - 0.025), b - a, 0.05, transform=ax.get_xaxis_transform(),
                                           fill=False, ec=color, alpha=alpha_line, lw=lw, clip_on=False))
                ax.set_title(rf"$\mu^* = {mu:g}$", fontsize=26, pad=8)
                ax.set_xlabel(r"$\mu_0$", fontsize=24, labelpad=0)
                ax.xaxis.set_label_coords(0.5, -0.11)
                ax.tick_params(labelsize=19)
                ax.set_ylabel(ylabel, fontsize=24, labelpad=4)
            axes[i, 0].annotate(rf"$\alpha_{{\rm TES}}^* = {1 + ALPHA_PER_PULL * tes:g}$", xy=(-0.47, 0.5), xycoords="axes fraction",
                                rotation=90, ha="center", va="center", fontsize=28)
        paper_style.frame_figure(fig, TITLES[key], suptitle_size=32, suptitle_y=0.988)
        fig.subplots_adjust(left=0.15, right=0.985, top=0.905, bottom=0.095, wspace=0.36, hspace=0.62)
        paper_style.save(fig, os.path.join(out_dir, f"asimov_curves_higgs_{key}"))
        print(f"saved {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["compute", "plot", "all"], default="all")
    parser.add_argument("--out_dir", default=os.path.join(HERE, "output"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "asimov_curves.npz")
    if args.stage in ("compute", "all"):
        compute(path)
    if args.stage in ("plot", "all"):
        plot(path, args.out_dir)


if __name__ == "__main__":
    main()
