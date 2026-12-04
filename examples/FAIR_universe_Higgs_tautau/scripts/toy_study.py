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

jax.config.update("jax_enable_x64", True)

print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Throw toys at a grid of true (mu_htautau, TES) points, fit the "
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
        help="Comma-separated subset of {hist,nsbi} to build and fit. Default: both. "
             "Use 'hist' alone to skip the NSBI model (e.g. while its fit stability "
             "is under investigation).",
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
    """Return the set of (mu_true, tes_true, toy_index, model_type) rows already
    present in results_path, so a restarted run can skip re-fitting them."""
    completed = set()
    if os.path.exists(results_path):
        with open(results_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed.add((
                    float(row["mu_true"]), float(row["tes_true"]),
                    int(row["toy_index"]), row["model_type"],
                ))
    return completed


def append_result_row(results_path, row, fieldnames):
    """Append one row to results_path, creating it (with header) if needed.
    The header write uses exclusive-create (O_CREAT|O_EXCL, atomic at the OS
    level) so that when multiple worker processes race to write the very
    first row of a fresh file, only one of them actually writes the header
    -- the rest see FileExistsError and just append their row. (A plain
    `not os.path.exists(...)` check has a real race here: with N workers
    all finishing their first task around the same moment on an empty
    file, more than one can see "doesn't exist yet" and each write its own
    header, corrupting the file with a header row buried mid-file.)"""
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    if not os.path.exists(results_path):
        try:
            with open(results_path, "x", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        except FileExistsError:
            pass  # another worker won the race and already created it
    with open(results_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def save_nll_plot(scan_data, output_dir, output_name, parameter_label, scan_range):
    """Plot one or more (points, nll) scan curves on shared axes and save the
    figure. Adapted from parameter_fitting.py's save_nll_plot, generalized to
    take an explicit output filename and x-axis range instead of hardcoding
    both to the single-scan use case there."""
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
    """Per grid point, histogram the fitted mu_htautau and fitted TES values for
    one model_type ('hist' or 'nsbi'), with the true value marked."""
    os.makedirs(plots_dir, exist_ok=True)
    df = pd.read_csv(results_path)
    df = df[df["model_type"] == model_type]

    for mu_true, tes_true in grid_points:
        sel = df[np.isclose(df["mu_true"], mu_true) & np.isclose(df["tes_true"], tes_true)]
        if sel.empty:
            logger.warning(f"No {model_type} toy results for mu_true={mu_true}, tes_true={tes_true}")
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        axes[0].hist(sel["fitted_mu_htautau"], bins=30, color="steelblue", edgecolor="black", alpha=0.8)
        axes[0].axvline(mu_true, color="red", linestyle="--", linewidth=2, label=f"true = {mu_true}")
        axes[0].set_xlabel(r"Fitted $\mu_{h\tau\tau}$", fontsize=16)
        axes[0].set_ylabel("Toys", fontsize=16)
        axes[0].legend(fontsize=12, frameon=False)

        axes[1].hist(sel["fitted_TES"], bins=30, color="darkorange", edgecolor="black", alpha=0.8)
        axes[1].axvline(tes_true, color="red", linestyle="--", linewidth=2, label=f"true = {tes_true}")
        axes[1].set_xlabel("Fitted TES", fontsize=16)
        axes[1].set_ylabel("Toys", fontsize=16)
        axes[1].legend(fontsize=12, frameon=False)

        hep.atlas.label(data=False, label="Internal", loc=0, ax=axes[0])

        fig.suptitle(
            f"{model_type.upper()} toy study: true "
            rf"$\mu_{{h\tau\tau}}$={mu_true}, true TES={tes_true} (N={len(sel)})",
            fontsize=14,
        )
        fig.tight_layout()

        out_path = os.path.join(plots_dir, f"toy_dist_{model_type}_mu{mu_true}_tes{tes_true}.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved plot: {out_path}")


def plot_fit_time_comparison(results_path, plots_dir):
    """Box plot of perform_fit() wall-clock time, one box per model_type actually
    present in the results (works for a single model or several), plus a
    mean+/-std summary."""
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
    """Box plot(s) of full profile-scan wall-clock time, LRS vs FTS: one overall
    comparison pooled across all models present, plus a per-model breakdown
    (one subplot per model_type) when more than one model was run. Also saves
    a mean+/-std summary CSV."""
    os.makedirs(plots_dir, exist_ok=True)
    df = pd.read_csv(results_path)
    model_types = sorted(df["model_type"].unique())

    # --- Overall LRS vs FTS, pooled across models ---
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

    # --- Per-model breakdown ---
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

    # --- Summary CSV: mean/std/count per model_type x stat-type ---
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


def insert_suffix(path, suffix):
    """`path` with `suffix` inserted before the extension (or appended to a directory)."""
    if not suffix:
        return path
    root, ext = os.path.splitext(path.rstrip("/"))
    return f"{root}{suffix}{ext}" if ext else f"{path.rstrip('/')}{suffix}"


# Fallback profile bounds when the config's construction_study block has no scan_bounds (see
# load_scan_bounds, which every study reads them through). The true values must lie strictly inside:
# with TES* = +-1 on bounds [-1, 1], TES_hat was clamped in about half the toys and mu_hat shifted by
# 0.2-0.3 s.e. (output/archive/MANIFEST_20261014.md).
SCAN_BOUNDS = {"TES": (-2.0, 2.0)}  # JES is not fitted (held at nominal, config_fit_histogram.yml)


def load_scan_bounds(config_workflow, override=None):
    """{name: (lo, hi)} profile bounds: the config's scan_bounds (SCAN_BOUNDS if absent), with each
    "NAME=LO,HI" entry of `override` replacing that parameter's bounds."""
    bounds = {name: tuple(float(v) for v in b)
              for name, b in config_workflow.get("scan_bounds", SCAN_BOUNDS).items()}
    for entry in override or []:
        name, values = entry.split("=")
        lo, hi = (float(v) for v in values.split(","))
        bounds[name] = (lo, hi)
    return bounds


def yield_scale_path(path, yield_scale):
    """Output path for a run at `yield_scale`: unchanged at 1, otherwise with "_x{yield_scale}"
    inserted before the extension (or appended to a directory)."""
    return path if yield_scale == 1 else insert_suffix(path, f"_x{yield_scale:g}")


_consistency_reported = set()


def check_toy_fit_consistency(model, true_param_vec, freeze_params=(), bounds=None):
    """Guard against a nuisance that is varied in the toys but not estimated in the fit (the toy
    ensemble would then not be one the procedure can cover). Raises if a parameter whose true value
    differs from its nominal (`model["init_values"]`) is frozen in the fit, or if a fit bound
    excludes the true value or pins it (lo == hi). Warns once per process when a true value sits on
    a fit bound (the restricted MLE is then clamped in about half the toys, which biases the other
    parameters through their correlations), and logs once the systematics of the workspace that are
    not model parameters, i.e. held at their nominal template in both the toys and the fit."""
    list_params = model["list_params"]
    init = np.asarray(model["init_values"], dtype=float)
    true_param_vec = np.asarray(true_param_vec, dtype=float)
    freeze_params = set(freeze_params or ())
    for name, (lo, hi) in (bounds or {}).items():
        if name not in list_params:
            raise ValueError(f"Fit bound on {name}, which is not a model parameter ({list_params}).")
    for i, name in enumerate(list_params):
        true_value = true_param_vec[i]
        if true_value != init[i] and name in freeze_params:
            raise ValueError(f"{name} is varied in the toys (true {true_value:g}, nominal {init[i]:g}) "
                             f"but frozen in the fit.")
        if bounds and name in bounds:
            lo, hi = bounds[name]
            if lo == hi or not lo <= true_value <= hi:
                raise ValueError(f"Fit bounds {name} in [{lo:g}, {hi:g}] exclude or pin its true value {true_value:g}.")
            key = ("on_bound", name, float(true_value))
            if true_value in (lo, hi) and key not in _consistency_reported:
                _consistency_reported.add(key)
                logger.warning(f"True {name} = {true_value:g} lies on its fit bound [{lo:g}, {hi:g}]: the "
                               f"restricted MLE is clamped in about half the toys, biasing the POI.")
    if "nominal_in_both" not in _consistency_reported:
        _consistency_reported.add("nominal_in_both")
        modifiers = {mod["name"] for channel in model["model"].workspace["channels"]
                     for sample in channel.get("samples", []) for mod in sample.get("modifiers", [])}
        held = sorted(modifiers - set(list_params))
        if held:
            logger.info(f"Held at nominal in both toys and fit (not model parameters): {held}")


def build_model(fit_config_path, measurement, yield_scale=1.0):
    """Build the workspace + sbi_parametric_model + inference wrapper for one
    fit config, and return everything the per-toy loop needs, keyed by this
    model's OWN parameter ordering (never share this with another model's
    ordering -- list_parameters ordering is not guaranteed to match between
    the histogram and NSBI workspaces, since they scan different channel /
    sample structures). yield_scale != 1 scales every binned yield
    (workspace_builder.scale_workspace), i.e. a sample size of yield_scale
    times the nominal one; binned (histogram) configs only."""
    workspace = nsbi_common_utils.workspace_builder.WorkspaceBuilder(config_path=fit_config_path).build()
    if yield_scale != 1:
        workspace = nsbi_common_utils.workspace_builder.scale_workspace(workspace, yield_scale)
    model = nsbi_common_utils.models.sbi_parametric_model(workspace=workspace, measurement_to_fit=measurement)

    list_params, init_values = model.get_model_parameters()
    num_unconstrained        = model.num_unconstrained_param
    idx_mu  = list_params.index("mu_htautau")
    idx_tes = list_params.index("TES")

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
        "idx_tes": idx_tes,
    }


def main():
    args = parse_args()
    config_workflow = load_config(args.config)["toy_study"]

    seed          = config_workflow["seed"]
    n_toys        = args.n_toys if args.n_toys is not None else config_workflow["n_toys"]
    fit_strategy  = config_workflow.get("fit_strategy", 2)
    freeze_params = config_workflow.get("freeze_params", [])
    grid_cfg      = config_workflow["grid"]
    if "points" in grid_cfg:
        grid_points = [tuple(p) for p in grid_cfg["points"]]
    else:
        grid_points = [(mu, tes) for mu in grid_cfg["mu_htautau"] for tes in grid_cfg["TES"]]
    plots_dir     = config_workflow["output"]["plots_dir"]
    results_path  = config_workflow["output"]["results_path"]
    measurement   = config_workflow["measurement"]

    ts_config   = config_workflow["test_statistics"]
    scan_param  = ts_config["scan_parameter"]
    scan_range  = tuple(ts_config["scan_range"])
    scan_size   = ts_config["scan_size"]
    scan_grid   = np.linspace(scan_range[0], scan_range[1], scan_size)
    focus_cfg   = ts_config["focus"]
    focus_function = trunct(a=focus_cfg["a"], b=focus_cfg["b"], df=focus_cfg["df"],
                             mu=focus_cfg["mu"], sigma=focus_cfg["sigma"])

    requested_models = [m.strip() for m in args.models.split(",") if m.strip()]
    logger.info(f"Building workspace(s)/model(s) for: {requested_models} (one-time, expensive: I/O + JIT)")
    model_builders = {
        "hist": lambda: build_model(config_workflow["histogram_fit_config"], measurement),
        "nsbi": lambda: build_model(config_workflow["nsbi_fit_config"], measurement),
    }
    models = {mt: model_builders[mt]() for mt in requested_models}

    n_total     = len(grid_points) * n_toys
    child_seeds = np.random.SeedSequence(seed).spawn(n_total)

    completed = load_completed_toys(results_path)
    fieldnames = [
        "mu_true", "tes_true", "toy_index", "model_type",
        "fit_time_seconds", "lrs_scan_time_seconds", "fts_scan_time_seconds",
        "fitted_mu_htautau", "fitted_mu_ztautau", "fitted_mu_ttbar",
        "fitted_TES", "fitted_JES",
    ]

    logger.info(f"Grid: {len(grid_points)} points x {n_toys} toys x {len(models)} model(s) "
                f"= {n_total * len(models)} total fits")
    if completed:
        logger.info(f"Resuming: {len(completed)} (grid point, toy, model) fits already recorded, will be skipped")

    flat_counter = 0
    for mu_true, tes_true in grid_points:
        for toy_index in range(n_toys):
            rng_seed = child_seeds[flat_counter]
            flat_counter += 1

            for model_type, m in models.items():
                if (mu_true, tes_true, toy_index, model_type) in completed:
                    continue

                true_param_vec = np.array(m["init_values"], dtype=float, copy=True)
                true_param_vec[m["idx_mu"]]  = mu_true
                true_param_vec[m["idx_tes"]] = tes_true

                rng = np.random.default_rng(rng_seed)
                toy = m["model"].throw_toy(true_param_vec, rng)
                m["model"].set_observed_data(**toy)

                t0 = time.perf_counter()
                m["inference"].perform_fit(fit_strategy=fit_strategy, freeze_params=freeze_params)
                fit_time = time.perf_counter() - t0

                lrs_time = fts_time = np.nan
                if not args.skip_scans:
                    t0 = time.perf_counter()
                    lrs_points, lrs_nll = m["inference"].perform_profile_scan(
                        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
                        freeze_params=freeze_params, focus_function=None)
                    lrs_time = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    fts_points, fts_nll = m["inference"].perform_profile_scan(
                        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy,
                        freeze_params=freeze_params, focus_function=focus_function)
                    fts_time = time.perf_counter() - t0

                    # Save one example LRS-vs-FTS scan comparison per grid point
                    # (the first toy drawn there), across whichever models are running.
                    if toy_index == 0:
                        scan_data = [
                            {'points': lrs_points, 'nll': lrs_nll, 'label': "LRS", 'style': "-", 'color': "black"},
                            {'points': fts_points, 'nll': fts_nll, 'label': "FTS", 'style': "--", 'color': "crimson"},
                        ]
                        save_nll_plot(
                            scan_data, plots_dir,
                            f"nll_scan_example_{model_type}_mu{mu_true}_tes{tes_true}.png",
                            parameter_label=r'$\mu_{h\tau\tau}$' if scan_param == "mu_htautau" else scan_param,
                            scan_range=scan_range,
                        )

                fitted = m["inference"].pulls_global_fit
                if fitted is None or np.any(np.isnan(fitted)):
                    logger.warning(
                        f"Fit failed/NaN: model={model_type}, mu_true={mu_true}, "
                        f"tes_true={tes_true}, toy={toy_index}"
                    )

                row = {
                    "mu_true": mu_true, "tes_true": tes_true, "toy_index": toy_index,
                    "model_type": model_type, "fit_time_seconds": fit_time,
                    "lrs_scan_time_seconds": lrs_time, "fts_scan_time_seconds": fts_time,
                }
                for p in m["list_params"]:
                    row[f"fitted_{p}"] = fitted[m["list_params"].index(p)]
                append_result_row(results_path, row, fieldnames)

            if toy_index % 10 == 0:
                logger.info(
                    f"mu_true={mu_true}, tes_true={tes_true}: toy {toy_index}/{n_toys} "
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
