import os
import argparse
import logging
import warnings

import numpy as np
import jax
import matplotlib.pyplot as plt
import mplhep as hep
from iminuit import Minuit

from toy_study import build_model, save_nll_plot, load_config
from nsbi_common_utils.trunct import trunct

# Scoped experiment: apply bounds only here, to test whether they fix the
# NSBI contour pathology, before committing to threading bounds through
# inference.py/sbi_parametric_model.py everywhere. Matches the range chosen
# in KNOWN_ISSUES.md's proposed fix (exactly the trained interpolation
# region, no extrapolation).
CONTOUR_BOUNDS = {"TES": (-1.0, 1.0)}  # JES is not fitted (held at nominal, config_fit_histogram.yml)

# Delta(-2lnL) thresholds for a 2-dof joint confidence region (chi2.ppf at
# 2 dof): 68% and 95%.
CONTOUR_LEVELS = {"1sigma": 2.30, "2sigma": 5.99}


def fit_with_bounds(inf, bounds, fit_strategy, freeze_params):
    """Mirror inference.perform_fit()'s Minuit setup, but with `bounds`
    ({name: (lo, hi)}) applied via m.limits -- a standalone, scoped test of
    bounded optimization without modifying inference.py itself."""
    m = Minuit(inf.model_nll, inf.initial_values, grad=inf.model_grad,
               name=tuple(inf.list_parameters))
    m.errordef = Minuit.LEAST_SQUARES
    for name, (lo, hi) in bounds.items():
        m.limits[name] = (lo, hi)
    for p in freeze_params:
        m.fixed[p] = True
    m.strategy = fit_strategy
    m.migrad()
    print(f'fit (bounded {bounds}): \n {m}')
    return m

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def save_grid_contour_plot(x_grid, y_grid, f_grid, plots_dir, output_name, best_fit):
    """Plot Delta(-2lnL) contour lines from a fixed-grid function scan
    (Minuit.contour(..., grid=...)) of mu_htautau vs TES, with the best-fit
    point marked, and save.

    Unlike mncontour (which minimises over all other parameters at each
    traced point and can fail to even start if that minimization is
    unstable), this is a raw function evaluation on a fixed grid -- other
    parameters stay fixed at their fitted values, so it always produces a
    result and is useful to see the shape of the surface even when it's
    pathological."""
    os.makedirs(plots_dir, exist_ok=True)

    f_grid = np.asarray(f_grid)
    if f_grid.shape == (len(x_grid), len(y_grid)):
        f_grid = f_grid.T  # matplotlib expects Z.shape == (len(y_grid), len(x_grid))

    plt.figure(figsize=(8, 8))

    plt.contour(x_grid, y_grid, f_grid, levels=[CONTOUR_LEVELS["1sigma"]],
                colors="black", linestyles="-", linewidths=2)
    plt.contour(x_grid, y_grid, f_grid, levels=[CONTOUR_LEVELS["2sigma"]],
                colors="steelblue", linestyles="--", linewidths=2)
    plt.plot([], [], color="black", linestyle="-", linewidth=2, label=r"68% CL (1$\sigma$)")
    plt.plot([], [], color="steelblue", linestyle="--", linewidth=2, label=r"95% CL (2$\sigma$)")

    plt.plot(*best_fit, marker='*', color='black', markersize=15, linestyle='None', label="Best fit")

    plt.xlabel(r'$\mu_{h\tau\tau}$', fontsize=20)
    plt.ylabel("TES", fontsize=20)
    plt.legend(fontsize=14, frameon=False)

    hep.atlas.label(data=False, label="Internal", loc=0)

    output_path = os.path.join(plots_dir, output_name)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot LRS vs FTS profile-scan curves and the mu_htautau-vs-TES "
                     "Minuit confidence contour, evaluated on the Asimov "
                     "(nominal, unfluctuated) dataset -- no toy thrown."
    )
    parser.add_argument(
        "--config", type=str, default="config.pipeline.yaml",
        help="Path to the main pipeline configuration file.",
    )
    parser.add_argument(
        "--models", type=str, default="hist,nsbi",
        help="Comma-separated subset of {hist,nsbi} to build and scan. Default: both.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config_workflow = load_config(args.config)["toy_study"]

    fit_strategy  = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    plots_dir     = config_workflow["output"]["plots_dir"]
    measurement   = config_workflow["measurement"]

    ts_config   = config_workflow["test_statistics"]
    scan_param  = ts_config["scan_parameter"]
    scan_range  = tuple(ts_config["scan_range"])
    scan_size   = ts_config["scan_size"]
    scan_grid   = np.linspace(scan_range[0], scan_range[1], scan_size)
    focus_cfg   = ts_config["focus"]
    focus_function = trunct(a=focus_cfg["a"], b=focus_cfg["b"], df=focus_cfg["df"],
                             mu=focus_cfg["mu"], sigma=focus_cfg["sigma"])

    fit_config_paths = {
        "hist": config_workflow["histogram_fit_config"],
        "nsbi": config_workflow["nsbi_fit_config"],
    }
    requested_models = [m.strip() for m in args.models.split(",") if m.strip()]

    for model_type in requested_models:
        logger.info(f"Building {model_type} model (Asimov / nominal expected data, no toy)")
        m = build_model(fit_config_paths[model_type], measurement)

        logger.info(f"Running global fit for {model_type} (needed for Stat Only, which fixes "
                    f"nuisance params at their global-fit values)")
        m["inference"].perform_fit(fit_strategy=fit_strategy, freeze_params=freeze_params)

        logger.info(f"Scanning LRS (Stat+Syst / Stat Only) for {model_type}")
        lrs_points, lrs_nll, lrs_points_stat, lrs_nll_stat = m["inference"].perform_profile_scan(
            parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
            freeze_params=freeze_params, doStatOnly=True, focus_function=None)

        logger.info(f"Scanning FTS (Stat+Syst / Stat Only) for {model_type}")
        fts_points, fts_nll, fts_points_stat, fts_nll_stat = m["inference"].perform_profile_scan(
            parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
            freeze_params=freeze_params, doStatOnly=True, focus_function=focus_function)

        scan_data = [
            {'points': lrs_points, 'nll': lrs_nll, 'label': "LRS: Stat+Syst", 'style': "-", 'color': "black"},
            {'points': lrs_points_stat, 'nll': lrs_nll_stat, 'label': "LRS: Stat Only", 'style': "--", 'color': "black"},
            {'points': fts_points, 'nll': fts_nll, 'label': "FTS: Stat+Syst", 'style': "-", 'color': "crimson"},
            {'points': fts_points_stat, 'nll': fts_nll_stat, 'label': "FTS: Stat Only", 'style': "--", 'color': "crimson"},
        ]
        out_path = save_nll_plot(
            scan_data, plots_dir, f"nll_scan_asimov_{model_type}.png",
            parameter_label=r'$\mu_{h\tau\tau}$' if scan_param == "mu_htautau" else scan_param,
            scan_range=scan_range,
        )
        logger.info(f"Saved plot: {out_path}")

        logger.info(f"Running bounded global fit for {model_type} (needed for the contour), "
                    f"bounds={CONTOUR_BOUNDS}")
        mnt = fit_with_bounds(m["inference"], CONTOUR_BOUNDS, fit_strategy, freeze_params)

        logger.info(f"Computing mu_htautau vs TES contour (fixed grid scan) for {model_type}")
        mu_contour_grid  = scan_grid
        tes_contour_grid = np.linspace(*CONTOUR_BOUNDS["TES"], scan_size)
        x_grid, y_grid, f_grid = mnt.contour(
            "mu_htautau", "TES", grid=(mu_contour_grid, tes_contour_grid), subtract_min=True)

        best_fit = (mnt.values["mu_htautau"], mnt.values["TES"])
        contour_path = save_grid_contour_plot(
            x_grid, y_grid, f_grid, plots_dir, f"contour_mu_tes_asimov_{model_type}.png", best_fit=best_fit)
        logger.info(f"Saved plot: {contour_path}")

    logger.info("Asimov LRS/FTS scan + contour plot workflow completed successfully.")


if __name__ == "__main__":
    main()
