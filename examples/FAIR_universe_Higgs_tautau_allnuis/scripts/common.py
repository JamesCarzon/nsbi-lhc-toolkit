"""Shared helpers for the all-nuisance FAIR Universe example.

Generalizes ../FAIR_universe_Higgs_tautau's (mu_htautau, TES) scripts (toy_study.build_model,
quantile_regression/perform_construction_study.py) to any set of nuisance parameters, read from the
pipeline config's construction_study.nuisances block: each true point is mu_htautau plus one value per
nuisance, and every results CSV is keyed by mu_true, <nuisance>_true for each nuisance, and toy_index.

Callers must set the JAX/threading environment (see construction_study.py) before importing this.
"""

import os
import io
import csv
import gc
import contextlib
import itertools
import logging

import numpy as np
import pandas as pd
import psutil
import yaml
import jax
import matplotlib.pyplot as plt

import nsbi_common_utils
from nsbi_common_utils.trunct import trunct

jax.config.update("jax_enable_x64", True)

logger = logging.getLogger(__name__)

POI = "mu_htautau"

# Reported intervals are floored at the physical boundary; the scan itself runs over the full
# scan_range (see construct_ci).
MU_FLOOR = 0.0

# Decimal places kept for design-point coordinates, so the floats written to and read back from the
# results CSVs compare equal (resuming relies on it).
DESIGN_DECIMALS = 6


# --- configuration ------------------------------------------------------------------------------

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_statistics_config(test_statistics_cfg):
    """`test_statistics.statistics` -> {name: focus dict or None (LRS)}; "focus_grid" entries are expanded
    over the cross product of their list-valued keys and named with name_template (as in
    ../FAIR_universe_Higgs_tautau/scripts/toy_study.py)."""
    statistics = {}
    for entry in test_statistics_cfg["statistics"]:
        if "focus_grid" in entry:
            grid = entry["focus_grid"]
            swept_keys = [k for k, v in grid.items() if isinstance(v, list)]
            fixed = {k: v for k, v in grid.items() if k not in swept_keys}
            for combo in itertools.product(*(grid[k] for k in swept_keys)):
                combo_dict = dict(zip(swept_keys, combo))
                statistics[entry["name_template"].format(**combo_dict)] = {**fixed, **combo_dict}
        else:
            statistics[entry["name"]] = entry["focus"]
    return statistics


def build_statistics(statistics_cfg):
    """{name: focus dict or None} -> {name: trunct(**focus) or None}. Built inside each worker, since
    frozen scipy distributions are not reliably picklable."""
    return {name: (trunct(**cfg) if cfg is not None else None) for name, cfg in statistics_cfg.items()}


def load_nuisances(config_workflow):
    """construction_study.nuisances -> {name: {"truth": (lo, hi), "bounds": (lo, hi)}}, in config order."""
    return {name: {"truth": tuple(float(v) for v in spec["truth"]),
                   "bounds": tuple(float(v) for v in spec["bounds"])}
            for name, spec in config_workflow["nuisances"].items()}


def fit_bounds(nuisances):
    """{name: (lo, hi)} profile bounds of every nuisance."""
    return {name: spec["bounds"] for name, spec in nuisances.items()}


def nuisance_design(nuisances, design_cfg):
    """True nuisance points, as a list of {name: value}: the centre of the truth box; if one_at_a_time,
    each nuisance alone at the low and high end of its truth range (the others at the centre); and
    n_random Latin-hypercube points in the box (seeded). Duplicates are dropped, order is kept."""
    names = list(nuisances)
    lo = np.array([nuisances[n]["truth"][0] for n in names])
    hi = np.array([nuisances[n]["truth"][1] for n in names])
    centre = 0.5 * (lo + hi)
    points = [centre]
    if design_cfg.get("one_at_a_time", True):
        for j in range(len(names)):
            for end in (lo[j], hi[j]):
                point = centre.copy()
                point[j] = end
                points.append(point)
    n_random = int(design_cfg.get("n_random", 0))
    if n_random:
        rng = np.random.default_rng(design_cfg.get("seed", 0))
        strata = np.stack([rng.permutation(n_random) for _ in names], axis=1)
        u = (strata + rng.uniform(size=strata.shape)) / n_random
        points.extend(lo + u * (hi - lo))
    design, seen = [], set()
    for point in points:
        key = tuple(np.round(point, DESIGN_DECIMALS))
        if key not in seen:
            seen.add(key)
            design.append(dict(zip(names, (float(v) for v in key))))
    return design


def key_columns(nuisances):
    """Columns identifying a true point in every results CSV."""
    return ["mu_true"] + [f"{name}_true" for name in nuisances]


def point_key(mu, point, nuisances):
    """(mu, value of each nuisance in config order): the true-point part of a results-row key."""
    return (float(mu),) + tuple(float(point[name]) for name in nuisances)


def load_completed(results_path, nuisances):
    """Set of point_key(...) + (toy_index,) already present in results_path (for resuming)."""
    completed = set()
    if os.path.exists(results_path):
        with open(results_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                completed.add(tuple(float(row[c]) for c in key_columns(nuisances)) + (int(row["toy_index"]),))
    return completed


def append_result_row(results_path, row, fieldnames):
    """Append one row, creating the file with its header if needed (exclusive create, so concurrent
    workers never write two headers)."""
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    if not os.path.exists(results_path):
        try:
            with open(results_path, "x", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        except FileExistsError:
            pass
    with open(results_path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
        f.flush()
        os.fsync(f.fileno())


def insert_suffix(path, suffix):
    """`path` with `suffix` inserted before the extension (or appended to a directory)."""
    if not suffix:
        return path
    root, ext = os.path.splitext(path.rstrip("/"))
    return f"{root}{suffix}{ext}" if ext else f"{path.rstrip('/')}{suffix}"


# --- model -------------------------------------------------------------------------------------

def build_model(fit_config_path, measurement, yield_scale=1.0):
    """Workspace + sbi_parametric_model + inference wrapper, with the model's own parameter ordering:
    {"model", "inference", "list_params", "init_values", "idx" ({name: index}), "idx_mu"}."""
    workspace = nsbi_common_utils.workspace_builder.WorkspaceBuilder(config_path=fit_config_path).build()
    if yield_scale != 1:
        workspace = nsbi_common_utils.workspace_builder.scale_workspace(workspace, yield_scale)
    model = nsbi_common_utils.models.sbi_parametric_model(workspace=workspace, measurement_to_fit=measurement)
    list_params, init_values = model.get_model_parameters()
    inference_obj = nsbi_common_utils.inference.inference(
        model_nll=model.model, initial_values=init_values, list_parameters=list_params,
        num_unconstrained_params=model.num_unconstrained_param, model_grad=model.model_grad,
    )
    idx = {name: i for i, name in enumerate(list_params)}
    return {"model": model, "inference": inference_obj, "list_params": list_params,
            "init_values": init_values, "idx": idx, "idx_mu": idx[POI]}


def truth_vector(model, mu, point):
    """Full parameter vector at mu_htautau = mu and nuisances `point` ({name: value})."""
    theta = np.array(model["init_values"], dtype=float, copy=True)
    theta[model["idx_mu"]] = mu
    for name, value in point.items():
        theta[model["idx"][name]] = value
    return theta


def data_driven_start(model, freeze_params, bounds, fit_strategy):
    """Fit the current data in two stages and make the result the starting point of every later fit
    on it (the inference object's initial_values, which seed perform_fit and each profile-scan point).

    From the nominal start, MIGRAD fails in about 2% of toys whose true mu_ztautau is 0.8: mu_ztautau is
    measured to ~0.001, so that is ~200 standard errors away, and the fit stalls part-way with mu_htautau
    far off. Stage 1 fits the free norm factors alone (POI and shape nuisances at nominal), which
    converges from there; stage 2 fits everything from stage 1's result. Returns stage 2's Minuit
    object (its values are the unconditional MLE); if stage 2 is invalid, stage 1's values seed the
    later fits instead."""
    inference = model["inference"]
    n_free_norm = model["model"].num_unconstrained_param
    shape = list(model["list_params"][n_free_norm:])
    inference.initial_values = np.asarray(model["init_values"], dtype=float)
    with contextlib.redirect_stdout(io.StringIO()):
        inference.perform_fit(fit_strategy=fit_strategy, freeze_params=[POI] + shape + list(freeze_params),
                              bounds=bounds)
        stage1 = np.array(inference.last_minuit.values)
        inference.initial_values = stage1
        inference.perform_fit(fit_strategy=fit_strategy, freeze_params=list(freeze_params), bounds=bounds)
    minuit = inference.last_minuit
    inference.initial_values = np.array(minuit.values) if minuit.valid else stage1
    return minuit


_consistency_reported = set()


def check_toy_fit_consistency(model, nuisances, true_param_vec, freeze_params=()):
    """Every fitted nuisance parameter must be listed in `nuisances` (and vice versa), none may be
    frozen, and each true value must lie strictly inside its profile bounds. Also logs once the
    workspace systematics that are not model parameters (held at nominal in both toys and fit)."""
    fitted = set(model["list_params"]) - {POI}
    if fitted != set(nuisances):
        raise ValueError(f"construction_study.nuisances {sorted(nuisances)} must list exactly the fitted "
                         f"nuisance parameters {sorted(fitted)}.")
    frozen = fitted & set(freeze_params or ())
    if frozen:
        raise ValueError(f"Nuisance parameters {sorted(frozen)} are frozen; every nuisance must be estimated.")
    for name, spec in nuisances.items():
        lo, hi = spec["bounds"]
        value = true_param_vec[model["idx"][name]]
        if not lo < value < hi:
            raise ValueError(f"True {name} = {value:g} is not strictly inside its profile bounds [{lo:g}, {hi:g}].")
    if "nominal_in_both" not in _consistency_reported:
        _consistency_reported.add("nominal_in_both")
        modifiers = {mod["name"] for channel in model["model"].workspace["channels"]
                     for sample in channel.get("samples", []) for mod in sample.get("modifiers", [])}
        held = sorted(modifiers - set(model["list_params"]))
        if held:
            logger.warning(f"Held at nominal in both toys and fit (not model parameters): {held}")


# --- parallel workers (see ../FAIR_universe_Higgs_tautau/scripts/quantile_regression/
#     perform_construction_study.py for why loky is driven directly and builds are serialized) -----

_EST_MEM_PER_WORKER_BYTES = 3.0 * 1024**3
_MEM_SAFETY_FRACTION = 0.6
MAX_CONCURRENT_BUILDS = 1
GC_EVERY_N_TOYS = 5

_build_semaphore = None
_worker_cache = {}
_toys_since_gc = 0


def select_n_jobs(n_jobs_config, explicit=False):
    """joblib-style n_jobs -> worker count; capped by available RAM unless given explicitly."""
    from nsbi_common_utils.quantile_regression import _select_n_jobs
    n_jobs = _select_n_jobs(n_jobs_config)
    if explicit:
        return n_jobs
    budget = psutil.virtual_memory().available * _MEM_SAFETY_FRACTION
    cap = max(1, int(budget // _EST_MEM_PER_WORKER_BYTES))
    if n_jobs > cap:
        logger.warning(f"Capping n_jobs={n_jobs} to {cap} by available memory.")
    return min(n_jobs, cap)


def init_worker(build_semaphore):
    """loky initializer: the shared build semaphore, and a leak threshold above the resident model."""
    global _build_semaphore
    _build_semaphore = build_semaphore
    import joblib.externals.loky.process_executor as _pe
    _pe._MAX_MEMORY_LEAK_SIZE = int(4 * 1024**3)


def get_cached_model(fit_config_path, measurement, yield_scale=1.0):
    key = (fit_config_path, measurement, yield_scale)
    if key not in _worker_cache:
        if _build_semaphore is not None:
            with _build_semaphore:
                _worker_cache[key] = build_model(fit_config_path, measurement, yield_scale)
        else:
            _worker_cache[key] = build_model(fit_config_path, measurement, yield_scale)
    return _worker_cache[key]


def periodic_gc():
    global _toys_since_gc
    _toys_since_gc += 1
    if _toys_since_gc >= GC_EVERY_N_TOYS:
        _toys_since_gc = 0
        gc.collect()


# --- intervals and summaries ---------------------------------------------------------------------

def construct_ci(scan_grid, stat, crit, true_value, floor=MU_FLOOR):
    """[min, max] of the scan points where the statistic is at or below its critical value, with the
    lower end floored at `floor`. Returns (lower, upper, length, covered); empty acceptance gives NaN
    bounds, zero length, not covered."""
    accepted = stat <= crit
    if not np.any(accepted):
        return np.nan, np.nan, 0.0, False
    lo, hi = float(scan_grid[accepted].min()), float(scan_grid[accepted].max())
    if floor is not None:
        lo = max(lo, floor)
        if lo > hi:
            return np.nan, np.nan, 0.0, False
    return lo, hi, hi - lo, bool(lo <= true_value <= hi)


def interval_fieldnames(statistic_names, alpha_levels):
    return [f"{name}_{lvl['sigma']}sigma_{field}" for name in statistic_names for lvl in alpha_levels
            for field in ("lower", "upper", "length", "covered")]


def summarize_and_plot(results_path, summary_path, paired_summary_path, plots_dir, statistic_names,
                       alpha_levels, nuisances, scan_grid):
    """Per-true-point summary (coverage, misses below/above, length quartiles, empty-interval rate),
    paired FTS/LRS length-ratio quartiles, and coverage/length boxplots vs. mu_htautau (each box spans
    the nuisance design points)."""
    df = pd.read_csv(results_path)
    keys = key_columns(nuisances)
    agg = {}
    for name in statistic_names:
        for lvl in alpha_levels:
            p = f"{name}_{lvl['sigma']}sigma"
            df[f"{p}_upper_below"] = df[f"{p}_upper"] < df["mu_true"]
            df[f"{p}_lower_above"] = df[f"{p}_lower"] > df["mu_true"]
            agg[f"{p}_coverage"] = (f"{p}_covered", "mean")
            agg[f"{p}_miss_below"] = (f"{p}_upper_below", "mean")
            agg[f"{p}_miss_above"] = (f"{p}_lower_above", "mean")
            agg[f"{p}_avg_length"] = (f"{p}_length", "mean")
            agg[f"{p}_length_q25"] = (f"{p}_length", lambda x: x.quantile(0.25))
            agg[f"{p}_length_q50"] = (f"{p}_length", "median")
            agg[f"{p}_length_q75"] = (f"{p}_length", lambda x: x.quantile(0.75))
            agg[f"{p}_nan_rate"] = (f"{p}_lower", lambda x: x.isna().mean())
    summary = df.groupby(keys).agg(n_toys=("toy_index", "count"), **agg).reset_index()
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}")

    # Paired per-toy FTS / LRS length ratio; the LRS length is floored at the scan spacing.
    grid_step = scan_grid[1] - scan_grid[0]
    ratio_cols = {}
    for lvl in alpha_levels:
        sigma = lvl["sigma"]
        lrs_length = df[f"LRS_{sigma}sigma_length"].clip(lower=grid_step)
        for name in statistic_names:
            if name != "LRS":
                ratio_cols[f"{name}_{sigma}sigma_ratio"] = df[f"{name}_{sigma}sigma_length"] / lrs_length
    ratios = pd.concat([df[keys], pd.DataFrame(ratio_cols)], axis=1)
    quartiles = ratios.groupby(keys).quantile([0.25, 0.5, 0.75]).unstack()
    quartiles.columns = [f"{col}_q{int(round(q * 100))}" for col, q in quartiles.columns]
    summary[keys + ["n_toys"]].merge(quartiles.reset_index(), on=keys).to_csv(paired_summary_path, index=False)
    logger.info(f"Saved paired summary: {paired_summary_path}")

    mu_values = sorted(summary["mu_true"].unique())
    os.makedirs(plots_dir, exist_ok=True)
    for lvl in alpha_levels:
        sigma = lvl["sigma"]
        for quantity, ylabel, ref, ylim in (("coverage", "Coverage", lvl["alpha"], (0, 1)),
                                            ("avg_length", "Average interval length", None, (0, None))):
            fig, ax = plt.subplots(figsize=(max(10, 0.35 * len(statistic_names) * len(mu_values)), 5))
            n = len(statistic_names)
            colors = plt.cm.tab20(np.linspace(0, 1, max(n, 2)))
            for i, name in enumerate(statistic_names):
                col = f"{name}_{sigma}sigma_{quantity}"
                data = [summary.loc[np.isclose(summary["mu_true"], mu), col].values for mu in mu_values]
                bp = ax.boxplot(data, positions=np.arange(len(mu_values)) * (n + 1) + i, widths=0.8,
                                patch_artist=True, showfliers=False)
                for box in bp["boxes"]:
                    box.set_facecolor(colors[i])
                bp["boxes"][0].set_label(name)
            if ref is not None:
                ax.axhline(ref, color="gray", linestyle=":", linewidth=1.5)
            ax.set_xticks(np.arange(len(mu_values)) * (n + 1) + (n - 1) / 2)
            ax.set_xticklabels([f"{mu:.1f}" for mu in mu_values])
            ax.set_xlabel(r"$\mu_{h\tau\tau}$ (true)")
            ax.set_ylabel(f"{ylabel} ({sigma}$\\sigma$)")
            ax.set_ylim(bottom=ylim[0], top=ylim[1])
            ax.legend(fontsize=7, frameon=False, ncol=min(n, 6))
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            out_path = os.path.join(plots_dir, f"{quantity}_boxplot_{sigma}sigma.png")
            fig.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Saved plot: {out_path}")
    return summary
