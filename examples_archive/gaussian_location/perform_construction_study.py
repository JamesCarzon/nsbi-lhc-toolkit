"""Construction (coverage) study for the Gaussian-location-scale example:
for a grid of true (mu, sigma) points, throws many toys, builds LRS/FTS
confidence intervals using the trained QR critical values, and checks
coverage + interval length. Mirrors
examples/FAIR_universe_Higgs_tautau/scripts/perform_construction_study.py's
_construct_ci / save_boxplot pattern, reimplemented here in closed-form
numpy (no Minuit/JAX, no per-worker model-build caching needed -- see
gaussian_location_model.py) and fully vectorized across all toys in a grid
cell at once.
"""
import argparse
import logging
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostRegressor

from nsbi_common_utils.trunct import trunct

import gaussian_location_model as glm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# The scan/QR domain is intentionally wider than the physical mu range
# (test_statistics.scan_range extends below 0 -- see config.yaml) so the
# profile scan and FTS's focus-weighted integral aren't truncated right at
# the mu=0 boundary. Reported intervals are still floored back to this
# value -- see _construct_ci_batch.
MU_FLOOR = 0.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Construction/coverage study for the Gaussian-location example."
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--n_toys", type=int, default=None, help="Override config's n_toys.")
    return parser.parse_args()


def _build_statistics(statistics_cfg):
    return {name: (trunct(**cfg) if cfg is not None else None) for name, cfg in statistics_cfg.items()}


def _construct_ci_batch(mu_grid, stat_grid, crit, mu_true, floor=None):
    """Vectorized _construct_ci over a batch of toys.
    stat_grid: (n_toys, M). crit: (n_toys, M) or (M,) -- QR-predicted
    critical value at each scan point (per toy, since it depends on the
    toy's own restricted_sigma_mle(mu) curve).

    `floor`, if given, truncates only the REPORTED lower bound (e.g. to
    mu's physical floor of 0) -- the accepted-region min/max above is still
    computed over the FULL (unclipped, deliberately extended below the
    physical floor -- see config.yaml's scan_range) mu_grid/stat_grid passed
    in, so the underlying focus-weighted integral already ran over the
    whole configured range; only the reported interval gets clipped. If the
    entire accepted region sits below the floor, the truncated interval is
    empty (mirrors examples/FAIR_universe_Higgs_tautau/scripts/perform_construction_study.py's
    _construct_ci).

    Returns (lo, hi, length, covered), each (n_toys,)."""
    accepted = stat_grid <= crit  # (n_toys, M)
    any_accepted = accepted.any(axis=1)

    masked_lo = np.where(accepted, mu_grid[None, :], np.inf)
    masked_hi = np.where(accepted, mu_grid[None, :], -np.inf)
    lo = masked_lo.min(axis=1)
    hi = masked_hi.max(axis=1)

    if floor is not None:
        lo = np.maximum(lo, floor)
        any_accepted = any_accepted & (lo <= hi)

    lo = np.where(any_accepted, lo, np.nan)
    hi = np.where(any_accepted, hi, np.nan)
    length = np.where(any_accepted, hi - lo, 0.0)
    covered = any_accepted & (lo <= mu_true) & (mu_true <= hi)
    return lo, hi, length, covered


def save_boxplot(summary, mu_values, value_cols, labels, ylabel, plots_dir, output_name,
                  reference_line=None, ylim=None):
    os.makedirs(plots_dir, exist_ok=True)
    n_series = len(value_cols)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    positions_base = np.arange(len(mu_values)) * (n_series + 1)

    fig, ax = plt.subplots(figsize=(max(10, n_series * len(mu_values) * 0.4), 6))
    legend_handles = []
    for i, (col, label) in enumerate(zip(value_cols, labels)):
        data = [summary.loc[np.isclose(summary["mu_true"], mu), col].values for mu in mu_values]
        positions = positions_base + i
        bp = ax.boxplot(data, positions=positions, widths=0.8, patch_artist=True)
        for box in bp["boxes"]:
            box.set_facecolor(colors[i % len(colors)])
        legend_handles.append(bp["boxes"][0])

    if reference_line is not None:
        ax.axhline(reference_line, color="gray", linestyle=":", linewidth=2)
    if ylim is not None:
        bottom, top = ylim
        ax.set_ylim(bottom=bottom if bottom is not None else ax.get_ylim()[0],
                    top=top if top is not None else ax.get_ylim()[1])

    ax.set_xticks(positions_base + (n_series - 1) / 2)
    ax.set_xticklabels([f"{mu:.2f}" for mu in mu_values])
    ax.set_xlabel(r"$\mu$ (true)", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.legend(legend_handles, labels, fontsize=9, frameon=False, ncol=min(n_series, 5))
    fig.tight_layout()

    out_path = os.path.join(plots_dir, output_name)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")


def main():
    args = parse_args()
    cfg = glm.load_config(args.config)
    cs_cfg = cfg["construction_study"]

    seed = cs_cfg["seed"]
    n_toys = args.n_toys if args.n_toys is not None else cs_cfg["n_toys"]
    n = cfg["model"]["n"]
    mu_grid_true = cs_cfg["grid"]["mu"]
    sigma_grid_true = cs_cfg["grid"]["sigma"]

    ts_cfg = cfg["test_statistics"]
    scan_range = tuple(ts_cfg["scan_range"])
    scan_size = ts_cfg["scan_size"]
    mu_grid = np.linspace(scan_range[0], scan_range[1], scan_size)
    statistics_cfg = glm.load_statistics_config(ts_cfg)
    statistics = _build_statistics(statistics_cfg)
    statistic_names = list(statistics_cfg)

    qr_cfg = cfg["train_quantile_regression"]
    alpha_levels = qr_cfg["quantile_regression"]["alpha_levels"]
    models_dir = qr_cfg["output"]["models_dir"]

    qr_models = {}
    for name in statistic_names:
        qr = CatBoostRegressor()
        qr.load_model(os.path.join(models_dir, f"{name}_qr_model.cbm"))
        qr_models[name] = qr

    results_path = cs_cfg["output"]["results_path"]
    summary_path = cs_cfg["output"]["summary_path"]
    plots_dir = cs_cfg["output"]["plots_dir"]
    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    grid_points = [(mu, sigma) for mu in mu_grid_true for sigma in sigma_grid_true]
    logger.info(f"Grid: {len(grid_points)} points x {n_toys} toys = {len(grid_points) * n_toys} total toys")

    rng = np.random.default_rng(seed)
    rows = []
    for mu_true, sigma_true in grid_points:
        x = rng.normal(mu_true, sigma_true, size=(n_toys, n))
        sigma_hat_grid = glm.restricted_sigma_mle(x, mu_grid)  # (n_toys, M)
        nll_raw_grid = glm.profile_nll(x, mu_grid, sigma_hat=sigma_hat_grid)

        pred_params = np.column_stack([
            np.tile(mu_grid, n_toys),
            sigma_hat_grid.reshape(-1),
        ])  # (n_toys*M, 2)

        # Compute every (statistic, level) pair's CI arrays over all toys at
        # once, then assemble per-toy rows below.
        per_stat_ci = {}
        for name in statistic_names:
            stat_grid = glm.to_test_statistic(mu_grid, nll_raw_grid, statistics[name])
            crit = qr_models[name].predict(pred_params).reshape(n_toys, scan_size, len(alpha_levels))
            for k, lvl in enumerate(alpha_levels):
                lo, hi, length, covered = _construct_ci_batch(mu_grid, stat_grid, crit[:, :, k], mu_true, floor=MU_FLOOR)
                per_stat_ci[(name, lvl["sigma"])] = (lo, hi, length, covered)

        for toy_index in range(n_toys):
            row = {"mu_true": mu_true, "sigma_true": sigma_true, "toy_index": toy_index}
            for name in statistic_names:
                for lvl in alpha_levels:
                    lo, hi, length, covered = per_stat_ci[(name, lvl["sigma"])]
                    prefix = f"{name}_{lvl['sigma']}sigma"
                    row[f"{prefix}_lower"] = lo[toy_index]
                    row[f"{prefix}_upper"] = hi[toy_index]
                    row[f"{prefix}_length"] = length[toy_index]
                    row[f"{prefix}_covered"] = bool(covered[toy_index])
            rows.append(row)

        logger.info(f"Done mu_true={mu_true}, sigma_true={sigma_true}")

    df = pd.DataFrame(rows)
    df.to_csv(results_path, index=False)
    logger.info(f"Saved per-toy results: {results_path}")

    agg_kwargs = {}
    for name in statistic_names:
        for lvl in alpha_levels:
            prefix = f"{name}_{lvl['sigma']}sigma"
            agg_kwargs[f"{prefix}_avg_length"] = (f"{prefix}_length", "mean")
            agg_kwargs[f"{prefix}_coverage"] = (f"{prefix}_covered", "mean")
            agg_kwargs[f"{prefix}_nan_rate"] = (f"{prefix}_lower", lambda s: s.isna().mean())
    summary = df.groupby(["mu_true", "sigma_true"]).agg(n_toys=("toy_index", "count"), **agg_kwargs).reset_index()
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}")

    logger.info("Generating boxplots (one length + one coverage plot per confidence level).")
    for lvl in alpha_levels:
        sigma = lvl["sigma"]
        length_cols = [f"{name}_{sigma}sigma_avg_length" for name in statistic_names]
        coverage_cols = [f"{name}_{sigma}sigma_coverage" for name in statistic_names]
        save_boxplot(
            summary, mu_grid_true, length_cols, statistic_names,
            ylabel=f"Average CI length ({sigma}$\\sigma$)", plots_dir=plots_dir,
            output_name=f"length_boxplot_{sigma}sigma.png", ylim=(0, None),
        )
        save_boxplot(
            summary, mu_grid_true, coverage_cols, statistic_names,
            ylabel=f"Coverage proportion ({sigma}$\\sigma$)", plots_dir=plots_dir,
            output_name=f"coverage_boxplot_{sigma}sigma.png",
            reference_line=lvl["alpha"], ylim=(0, 1),
        )

    logger.info("Construction study workflow completed successfully.")


if __name__ == "__main__":
    main()
