"""Direct adaptation of FAIR_universe_Higgs_tautau/scripts/toy_study.py:
throws toys at a grid of true (mu, nu) points, fits both the histogram and
NSBI models to each, and plots fitted-parameter distributions plus a
fit-speed comparison. All scaffolding here (resumable CSV, SeedSequence
per-toy seeding, plotting helpers) is unchanged from the Higgs version --
only parameter names (mu_htautau -> mu, TES -> nu) and the now-2-parameter
model differ.
"""

import os
import csv
import time
import itertools
import argparse
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mplhep as hep
import yaml
import jax

import nsbi_common_utils
from nsbi_common_utils.trunct import trunct

import gmm_analytic

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)

# Applied ONLY to the NSBI model's fits/scans (never the histogram model --
# see KNOWN_ISSUES.md's Migrad-blowup entry for why: an unbounded fit is
# known to occasionally require thousands of function evaluations for
# certain toy realizations at boundary (mu, nu) grid points, because the
# per-event unbinned NLL can be poorly behaved far from the trained ratios'
# domain. Bounding to the physical/trained domain gives Migrad a wall to
# stay within.
import math as _math
NSBI_BOUNDS = {
    "mu": (-1.0, 5.0),  # extended below the physical floor -- see
                          # perform_construction_study.py's NSBI_BOUNDS comment.
    "nu_pull": (gmm_analytic.pull_from_nu(-0.5), gmm_analytic.pull_from_nu(0.5)),
}

# Applied to the histogram model's fits/scans too -- keeps nu_pull inside
# gmm_analytic.NU_FIT_RANGE (wider than the toys' nu range), matching perform_construction_study.py's
# SCAN_BOUNDS and train_quantile_regression.py's identical constant. This
# used to be left unbounded here while perform_construction_study.py
# bounded the same parameter, a train/test mismatch between the toy-fit and
# QR-pool-generation stages vs. the coverage-evaluation stage -- fixed so
# all three stages use the same Migrad conditions for the histogram model.
SCAN_BOUNDS = {"nu_pull": tuple(gmm_analytic.pull_from_nu(nu) for nu in gmm_analytic.NU_FIT_RANGE)}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Throw toys at a grid of true (mu, nu) points, fit the "
                     "histogram and NSBI models to each, and plot fitted-parameter "
                     "distributions and a fit-speed comparison."
    )
    parser.add_argument(
        "--config", type=str, default="config.pipeline.yaml",
        help="Path to the main pipeline configuration file.",
    )
    parser.add_argument(
        "--n_toys", type=int, default=None,
        help="Override the config's n_toys (e.g. for a quick smoke test).",
    )
    parser.add_argument(
        "--models", type=str, default="hist,nsbi",
        help="Comma-separated subset of {hist,nsbi} to build and fit. Default: both.",
    )
    parser.add_argument(
        "--skip_scans", action="store_true",
        help="Skip the LRS/FTS profile scans (and their example/timing plots); "
             "only run perform_fit() and produce fitted-parameter distribution plots.",
    )
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_statistics_config(test_statistics_cfg):
    """Expand a `test_statistics.statistics` config list into a flat
    {name: focus_dict_or_None} mapping. Each entry is either:
      - {"name": str, "focus": dict_or_None} -- passed through as-is
        (focus=None selects LRS for that name).
      - {"name_template": str, "focus_grid": dict} -- expanded via the
        cross product of any list-valued keys in focus_grid (scalar keys
        stay fixed across the sweep), with name_template.format(**combo)
        used to name each resulting entry.

    Returns plain dicts (not live scipy frozen-distribution objects) --
    frozen distributions aren't reliably picklable across joblib's process
    boundary, so callers should build trunct(**focus_dict) themselves,
    inside the worker, exactly where the focus function is actually needed.
    """
    statistics = {}
    for entry in test_statistics_cfg["statistics"]:
        if "focus_grid" in entry:
            grid = entry["focus_grid"]
            swept_keys = [k for k, v in grid.items() if isinstance(v, list)]
            fixed = {k: v for k, v in grid.items() if k not in swept_keys}
            for combo in itertools.product(*(grid[k] for k in swept_keys)):
                combo_dict = dict(zip(swept_keys, combo))
                name = entry["name_template"].format(**combo_dict)
                statistics[name] = {**fixed, **combo_dict}
        else:
            statistics[entry["name"]] = entry["focus"]
    return statistics


def load_completed_toys(results_path):
    """Return the set of (mu_true, nu_true, toy_index, model_type) rows already
    present in results_path, so a restarted run can skip re-fitting them."""
    completed = set()
    if os.path.exists(results_path):
        with open(results_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed.add((
                    float(row["mu_true"]), float(row["nu_true"]),
                    int(row["toy_index"]), row["model_type"],
                ))
    return completed


def append_result_row(results_path, row, fieldnames):
    """Append one row to results_path, creating it (with header) if needed.
    Header write uses exclusive-create so concurrent workers racing to write
    the first row of a fresh file don't corrupt it with a mid-file header."""
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    if not os.path.exists(results_path):
        try:
            with open(results_path, "x", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        except FileExistsError:
            pass
    with open(results_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def save_nll_plot(scan_data, output_dir, output_name, parameter_label, scan_range):
    """Plot one or more (points, nll) scan curves on shared axes and save the figure."""
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(10, 8))

    for item in scan_data:
        plt.plot(
            item['points'], item['nll'],
            label=item['label'], linestyle=item['style'],
            color=item['color'], linewidth=2,
        )

    plt.xlabel(parameter_label, fontsize=20)
    plt.ylabel(r"$-2\Delta \ln L$", fontsize=20)
    plt.legend(fontsize=14, frameon=False)
    plt.xlim(*scan_range)

    plt.axhline(1, color='gray', linestyle=':', alpha=0.5)
    plt.axhline(4, color='gray', linestyle=':', alpha=0.5)

    hep.atlas.label(data=False, label="Internal", loc=0)

    output_path = os.path.join(output_dir, output_name)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return output_path


def plot_toy_distributions(results_path, grid_points, plots_dir, model_type):
    """Per grid point, histogram the fitted mu and fitted nu values for one
    model_type ('hist' or 'nsbi'), with the true value marked."""
    os.makedirs(plots_dir, exist_ok=True)
    df = pd.read_csv(results_path)
    df = df[df["model_type"] == model_type]

    for mu_true, nu_true in grid_points:
        sel = df[np.isclose(df["mu_true"], mu_true) & np.isclose(df["nu_true"], nu_true)]
        if sel.empty:
            logger.warning(f"No {model_type} toy results for mu_true={mu_true}, nu_true={nu_true}")
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        axes[0].hist(sel["fitted_mu"], bins=30, color="steelblue", edgecolor="black", alpha=0.8)
        axes[0].axvline(mu_true, color="red", linestyle="--", linewidth=2, label=f"true = {mu_true}")
        axes[0].set_xlabel(r"Fitted $\mu$", fontsize=16)
        axes[0].set_ylabel("Toys", fontsize=16)
        axes[0].legend(fontsize=12, frameon=False)

        axes[1].hist(sel["fitted_nu"], bins=30, color="darkorange", edgecolor="black", alpha=0.8)
        axes[1].axvline(nu_true, color="red", linestyle="--", linewidth=2, label=f"true = {nu_true:.3f}")
        axes[1].set_xlabel(r"Fitted $\nu$", fontsize=16)
        axes[1].set_ylabel("Toys", fontsize=16)
        axes[1].legend(fontsize=12, frameon=False)

        hep.atlas.label(data=False, label="Internal", loc=0, ax=axes[0])

        fig.suptitle(
            f"{model_type.upper()} toy study: true "
            rf"$\mu$={mu_true}, true $\nu$={nu_true:.3f} (N={len(sel)})",
            fontsize=14,
        )
        fig.tight_layout()

        out_path = os.path.join(plots_dir, f"toy_dist_{model_type}_mu{mu_true}_nu{nu_true:.3f}.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved plot: {out_path}")


def plot_fit_time_comparison(results_path, plots_dir):
    """Box plot of perform_fit() wall-clock time, one box per model_type."""
    os.makedirs(plots_dir, exist_ok=True)
    df = pd.read_csv(results_path)
    model_types = sorted(df["model_type"].unique())

    fig, ax = plt.subplots(figsize=(8, 6))
    data = [df[df["model_type"] == mt]["fit_time_seconds"].values for mt in model_types]
    ax.boxplot(data, tick_labels=[mt.upper() for mt in model_types], showfliers=False)
    ax.set_ylabel("Fit wall-clock time [s]", fontsize=16)
    hep.atlas.label(data=False, label="Internal", loc=0, ax=ax)
    fig.tight_layout()

    out_path = os.path.join(plots_dir, "fit_time_comparison.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")

    summary = df.groupby("model_type")["fit_time_seconds"].agg(["mean", "std", "count"])
    logger.info(f"Fit-time summary:\n{summary}")
    summary_path = os.path.join(plots_dir, "fit_time_summary.csv")
    summary.to_csv(summary_path)
    logger.info(f"Saved timing summary: {summary_path}")


def plot_scan_time_comparison(results_path, plots_dir):
    """Box plot(s) of full profile-scan wall-clock time, LRS vs FTS."""
    os.makedirs(plots_dir, exist_ok=True)
    df = pd.read_csv(results_path)
    model_types = sorted(df["model_type"].unique())

    fig, ax = plt.subplots(figsize=(8, 6))
    data = [df["lrs_scan_time_seconds"].values, df["fts_scan_time_seconds"].values]
    ax.boxplot(data, tick_labels=["LRS", "FTS"], showfliers=False)
    ax.set_ylabel("Profile scan wall-clock time [s]", fontsize=16)
    hep.atlas.label(data=False, label="Internal", loc=0, ax=ax)
    fig.tight_layout()

    out_path = os.path.join(plots_dir, "scan_time_comparison.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")

    if len(model_types) > 1:
        fig, axes = plt.subplots(1, len(model_types), figsize=(7 * len(model_types), 6), sharey=True)
        for ax, mt in zip(axes, model_types):
            sel = df[df["model_type"] == mt]
            data = [sel["lrs_scan_time_seconds"].values, sel["fts_scan_time_seconds"].values]
            ax.boxplot(data, tick_labels=["LRS", "FTS"], showfliers=False)
            ax.set_title(mt.upper(), fontsize=14)
            ax.set_ylabel("Profile scan wall-clock time [s]", fontsize=16)
        fig.tight_layout()

        out_path = os.path.join(plots_dir, "scan_time_comparison_per_model.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved plot: {out_path}")

    long_df = df.melt(
        id_vars=["model_type"],
        value_vars=["lrs_scan_time_seconds", "fts_scan_time_seconds"],
        var_name="stat_type", value_name="scan_time_seconds",
    )
    long_df["stat_type"] = long_df["stat_type"].map(
        {"lrs_scan_time_seconds": "LRS", "fts_scan_time_seconds": "FTS"})
    summary = long_df.groupby(["model_type", "stat_type"])["scan_time_seconds"].agg(["mean", "std", "count"])
    logger.info(f"Scan-time summary:\n{summary}")
    summary_path = os.path.join(plots_dir, "scan_time_summary.csv")
    summary.to_csv(summary_path)
    logger.info(f"Saved timing summary: {summary_path}")


def yield_scale_path(path, yield_scale):
    """Output path for a run at `yield_scale`: unchanged at 1, otherwise with "_x{yield_scale}"
    inserted before the extension (or appended to a directory)."""
    if yield_scale == 1:
        return path
    root, ext = os.path.splitext(path.rstrip("/"))
    return f"{root}_x{yield_scale:g}{ext}" if ext else f"{path.rstrip('/')}_x{yield_scale:g}"


def build_model(fit_config_path, measurement, yield_scale=1.0):
    """Build the workspace + sbi_parametric_model + inference wrapper for one
    fit config, keyed by this model's OWN parameter ordering (never share
    across the histogram/NSBI models). yield_scale != 1 scales every binned
    yield (workspace_builder.scale_workspace), i.e. runs at a total rate of
    1050 * yield_scale (the templates are normalised to 50 pos + 1000 neg at mu=1)."""
    workspace = nsbi_common_utils.workspace_builder.WorkspaceBuilder(config_path=fit_config_path).build()
    if yield_scale != 1:
        workspace = nsbi_common_utils.workspace_builder.scale_workspace(workspace, yield_scale)
    model = nsbi_common_utils.models.sbi_parametric_model(workspace=workspace, measurement_to_fit=measurement)

    list_params, init_values = model.get_model_parameters()
    num_unconstrained = model.num_unconstrained_param
    idx_mu = list_params.index("mu")
    idx_nu = list_params.index("nu_pull")

    inference_obj = nsbi_common_utils.inference.inference(
        model_nll=model.model,
        initial_values=init_values,
        list_parameters=list_params,
        num_unconstrained_params=num_unconstrained,
        model_grad=model.model_grad,
    )

    return {
        "model": model,
        "inference": inference_obj,
        "list_params": list_params,
        "init_values": init_values,
        "idx_mu": idx_mu,
        "idx_nu": idx_nu,
    }


def main():
    args = parse_args()
    config_workflow = load_config(args.config)["toy_study"]

    seed = config_workflow["seed"]
    n_toys = args.n_toys if args.n_toys is not None else config_workflow["n_toys"]
    fit_strategy = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    grid_cfg = config_workflow["grid"]
    if "points" in grid_cfg:
        grid_points = [tuple(p) for p in grid_cfg["points"]]
    else:
        grid_points = [(mu, nu) for mu in grid_cfg["mu"] for nu in grid_cfg["nu"]]
    plots_dir = config_workflow["output"]["plots_dir"]
    results_path = config_workflow["output"]["results_path"]
    measurement = config_workflow["measurement"]

    ts_config = config_workflow["test_statistics"]
    scan_param = ts_config["scan_parameter"]
    scan_range = tuple(ts_config["scan_range"])
    scan_size = ts_config["scan_size"]
    scan_grid = np.linspace(scan_range[0], scan_range[1], scan_size)
    focus_cfg = ts_config["focus"]
    focus_function = trunct(a=focus_cfg["a"], b=focus_cfg["b"], df=focus_cfg["df"],
                             mu=focus_cfg["mu"], sigma=focus_cfg["sigma"])

    requested_models = [m.strip() for m in args.models.split(",") if m.strip()]
    logger.info(f"Building workspace(s)/model(s) for: {requested_models} (one-time, expensive: I/O + JIT)")
    model_builders = {
        "hist": lambda: build_model(config_workflow["histogram_fit_config"], measurement),
        "nsbi": lambda: build_model(config_workflow["nsbi_fit_config"], measurement),
    }
    models = {mt: model_builders[mt]() for mt in requested_models}

    n_total = len(grid_points) * n_toys
    child_seeds = np.random.SeedSequence(seed).spawn(n_total)

    completed = load_completed_toys(results_path)
    fieldnames = [
        "mu_true", "nu_true", "toy_index", "model_type",
        "fit_time_seconds", "lrs_scan_time_seconds", "fts_scan_time_seconds",
        "fitted_mu", "fitted_nu",
    ]

    logger.info(f"Grid: {len(grid_points)} points x {n_toys} toys x {len(models)} model(s) "
                f"= {n_total * len(models)} total fits")
    if completed:
        logger.info(f"Resuming: {len(completed)} (grid point, toy, model) fits already recorded, will be skipped")

    flat_counter = 0
    for mu_true, nu_true in grid_points:
        for toy_index in range(n_toys):
            rng_seed = child_seeds[flat_counter]
            flat_counter += 1

            for model_type, m in models.items():
                if (mu_true, nu_true, toy_index, model_type) in completed:
                    continue

                true_param_vec = np.array(m["init_values"], dtype=float, copy=True)
                true_param_vec[m["idx_mu"]] = mu_true
                true_param_vec[m["idx_nu"]] = gmm_analytic.pull_from_nu(nu_true)

                rng = np.random.default_rng(rng_seed)
                toy = m["model"].throw_toy(true_param_vec, rng)
                m["model"].set_observed_data(**toy)

                model_bounds = NSBI_BOUNDS if model_type == "nsbi" else SCAN_BOUNDS

                t0 = time.perf_counter()
                m["inference"].perform_fit(fit_strategy=fit_strategy, freeze_params=freeze_params,
                                            bounds=model_bounds)
                fit_time = time.perf_counter() - t0

                lrs_time = fts_time = np.nan
                if not args.skip_scans:
                    t0 = time.perf_counter()
                    lrs_points, lrs_nll = m["inference"].perform_profile_scan(
                        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
                        freeze_params=freeze_params, focus_function=None, bounds=model_bounds)
                    lrs_time = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    fts_points, fts_nll = m["inference"].perform_profile_scan(
                        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
                        freeze_params=freeze_params, focus_function=focus_function, bounds=model_bounds)
                    fts_time = time.perf_counter() - t0

                    if toy_index == 0:
                        scan_data = [
                            {'points': lrs_points, 'nll': lrs_nll, 'label': "LRS", 'style': "-", 'color': "black"},
                            {'points': fts_points, 'nll': fts_nll, 'label': "FTS", 'style': "--", 'color': "crimson"},
                        ]
                        save_nll_plot(
                            scan_data, plots_dir,
                            f"nll_scan_example_{model_type}_mu{mu_true}_nu{nu_true:.3f}.png",
                            parameter_label=r'$\mu$' if scan_param == "mu" else scan_param,
                            scan_range=scan_range,
                        )

                fitted = m["inference"].pulls_global_fit
                if fitted is None or np.any(np.isnan(fitted)):
                    logger.warning(
                        f"Fit failed/NaN: model={model_type}, mu_true={mu_true}, "
                        f"nu_true={nu_true}, toy={toy_index}"
                    )

                row = {
                    "mu_true": mu_true, "nu_true": nu_true, "toy_index": toy_index,
                    "model_type": model_type, "fit_time_seconds": fit_time,
                    "lrs_scan_time_seconds": lrs_time, "fts_scan_time_seconds": fts_time,
                    # "fitted_nu" is the physical angle, converted from the
                    # fitted "nu_pull" (the actual, dimensionless fit
                    # parameter -- see config_fit_nsbi.yml's Systematics
                    # comment / KNOWN_ISSUES.md for why fitting raw physical
                    # nu directly would be biased).
                    "fitted_mu": fitted[m["idx_mu"]],
                    "fitted_nu": gmm_analytic.nu_from_pull(fitted[m["idx_nu"]]),
                }
                append_result_row(results_path, row, fieldnames)

            if toy_index % 10 == 0:
                logger.info(
                    f"mu_true={mu_true}, nu_true={nu_true:.3f}: toy {toy_index}/{n_toys} "
                    f"({flat_counter}/{n_total} grid-toy iterations)"
                )

    logger.info("All fits complete. Generating plots.")
    for model_type in models:
        plot_toy_distributions(results_path, grid_points, plots_dir, model_type)
    if not args.skip_scans:
        plot_fit_time_comparison(results_path, plots_dir)
        plot_scan_time_comparison(results_path, plots_dir)

    logger.info("Toy study workflow completed successfully.")


if __name__ == "__main__":
    main()
