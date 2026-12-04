"""Critical-value error of quantile regression as a function of its training-set size, against fixed
asymptotic cutoffs, both scored against a high-statistics Monte Carlo (MC) ground truth.

Example-agnostic part of the examples' ``scripts/qr_size_vs_asymptotic.py``:

* ``mc_quantiles``: per grid cell (true parameters), the MC alpha-quantile Q_MC of every statistic
  and its bootstrap standard error.
* ``run_qr_sweep``: for each training size n and replicate r, a random subsample of n rows of the QR
  pool (drawn without replacement, seeded per (n, r)), one QR fit per statistic (``per_level``: one
  single-quantile model per level; otherwise one multi-quantile model), and its prediction at every
  cell's true parameters. Appends to a long CSV, resuming per (n, rep, statistic).
* ``run_tuning`` / ``best_params``: optional hyperparameter selection per (n, statistic[, level]) by
  k-fold cross-validated pinball loss over a fixed set of random candidates, on replicate 0's training
  set; the chosen settings are then used for every replicate of that size (``run_qr_sweep(tuned=...)``).
* ``error_table``: set-level relative MSE of each method against Q_MC, as in
  ``cutoff_comparison``: mean over cells of (estimate - Q_MC)^2 over the mean of Q_MC^2, per
  (statistic, level), plus the MC noise floor mean(se_MC^2) / mean(Q_MC^2).
* ``plot_error_vs_size``: one figure per level, one panel per statistic: QR median and interquartile
  range over replicates vs. n, the asymptotic method as a horizontal line, the MC floor as a band.

Estimates are "at the truth": QR is evaluated at each cell's true parameters, the asymptotic cutoffs
at the true parameter point.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from joblib import Parallel, delayed

from nsbi_common_utils.quantile_regression import train_qr_algorithm
from nsbi_common_utils.cutoff_comparison import (
    METHOD_STYLE, MC_COLOR, MUTED, parse_focus_name, _style_axis, _bootstrap_quantile_se, _save,
)

PRED_COLUMNS = ["method", "n_train", "rep", "statistic", "sigma", "alpha", "cell", "estimate"]
QR_STYLE = METHOD_STYLE["QR"]
ASYMPTOTIC_STYLE = {"Wilks": METHOD_STYLE["Wilks"], "C_S": METHOD_STYLE["S"]}


def size_grid(cfg):
    """{min, max, num} -> sorted unique integer training sizes, log-spaced; a list -> those sizes (lets a
    sweep be extended without moving the sizes already fitted)."""
    if isinstance(cfg, (list, tuple)):
        return sorted({int(n) for n in cfg})
    return sorted({int(round(n)) for n in np.logspace(np.log10(cfg["min"]), np.log10(cfg["max"]), cfg["num"])})


def mc_quantiles(mc, cell_cols, statistic_names, alpha_levels, n_boot=200, seed=0):
    """Q_MC and its bootstrap standard error per (cell, statistic, level).

    mc : DataFrame with ``cell_cols`` and ``{name}_value`` columns (one row per toy). Non-finite values
    are dropped per statistic. Returns columns cell, *cell_cols, statistic, sigma, alpha, n_toys, q_mc,
    se_mc; ``cell`` is the cell's index in sorted order of ``cell_cols``."""
    alphas = np.array([lvl["alpha"] for lvl in alpha_levels])
    rows = []
    for cell, (key, group) in enumerate(mc.groupby(cell_cols, sort=True)):
        key = key if isinstance(key, tuple) else (key,)
        for s_i, name in enumerate(statistic_names):
            x = group[f"{name}_value"].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            if len(x) == 0:
                continue
            rng = np.random.default_rng([seed, cell, s_i])
            q = np.quantile(x, alphas)
            se = _bootstrap_quantile_se(x, alphas, n_boot, rng)
            for l_i, lvl in enumerate(alpha_levels):
                rows.append({"cell": cell, **dict(zip(cell_cols, key)), "statistic": name,
                             "sigma": lvl["sigma"], "alpha": lvl["alpha"], "n_toys": len(x),
                             "q_mc": q[l_i], "se_mc": se[l_i]})
    return pd.DataFrame(rows)


def _base_kwargs(algorithm, algorithm_kwargs):
    kwargs = dict(algorithm_kwargs or {})
    if algorithm == "cat-gb":
        kwargs.setdefault("thread_count", 1)
        kwargs.setdefault("verbose", False)
        # No catboost_info/ training logs: many parallel fits writing the same file in a shared (NFS)
        # working directory made CatBoost abort the worker with an I/O error (2026-10-14).
        kwargs.setdefault("allow_writing_files", False)
    return kwargs


def _fit_predict(y, X, X_eval, alpha_levels, algorithm, algorithm_kwargs, per_level, level_kwargs=None):
    """QR fit(s) on (X, y) -> predictions at X_eval, shape (len(X_eval), n_levels). ``level_kwargs``
    (per_level only): one dict of extra hyperparameters per level, e.g. tuned per level."""
    ok = np.isfinite(y)
    y, X = y[ok], X[ok]
    kwargs = _base_kwargs(algorithm, algorithm_kwargs)
    if per_level:
        cols = []
        for l_i, lvl in enumerate(alpha_levels):
            kw = {**kwargs, **(level_kwargs[l_i] if level_kwargs else {})}
            model = train_qr_algorithm(test_statistics=y, parameters=X, algorithm=algorithm,
                                       alpha=float(lvl["alpha"]), param_dim=X.shape[1], algorithm_kwargs=kw)
            cols.append(np.asarray(model.predict(X_eval), dtype=float).reshape(-1))
        return np.column_stack(cols)
    model = train_qr_algorithm(test_statistics=y, parameters=X, algorithm=algorithm,
                               alpha=[float(lvl["alpha"]) for lvl in alpha_levels], param_dim=X.shape[1],
                               algorithm_kwargs=kwargs)
    return np.asarray(model.predict(X_eval), dtype=float).reshape(len(X_eval), len(alpha_levels))


def subsample(pool_len, n_train, rep, seed):
    """Row indices of the (n_train, rep) training set: n_train rows drawn without replacement, seeded by
    (seed, n_train, rep). Shared by the sweep and the tuning, so tuning sees exactly replicate 0's set."""
    return np.random.default_rng([seed, n_train, rep]).choice(pool_len, size=n_train, replace=False)


def _qr_job(n_train, rep, name, y_all, X_all, X_eval, alpha_levels, algorithm, algorithm_kwargs, per_level, seed,
            tuned=None):
    """One sweep fit. ``tuned``: hyperparameters for this (n_train, statistic) -- a dict (joint
    multi-quantile model) or a list of dicts, one per level (per_level)."""
    idx = subsample(len(y_all), n_train, rep, seed)
    if tuned is not None and not per_level:
        algorithm_kwargs = {**(algorithm_kwargs or {}), **tuned}
    pred = _fit_predict(y_all[idx], X_all[idx], X_eval, alpha_levels, algorithm, algorithm_kwargs, per_level,
                        level_kwargs=tuned if per_level else None)
    return [{"method": "QR", "n_train": n_train, "rep": rep, "statistic": name, "sigma": lvl["sigma"],
             "alpha": lvl["alpha"], "cell": cell, "estimate": float(pred[cell, l_i])}
            for l_i, lvl in enumerate(alpha_levels) for cell in range(len(X_eval))]


def _append_rows(path, rows, columns=PRED_COLUMNS):
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def part_path(path, tag):
    """'<root>_part-TAG<ext>' for tag, else path: one host's share of a split run (several hosts must not
    append to one CSV over NFS)."""
    if not tag:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}_part-{tag}{ext}"


def read_parts(path):
    """``path`` and every '<root>_part-*<ext>' next to it, concatenated (empty DataFrame if none exist)."""
    import glob
    root, ext = os.path.splitext(path)
    paths = ([path] if os.path.exists(path) else []) + sorted(glob.glob(f"{root}_part-*{ext}"))
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True) if paths else pd.DataFrame()


def run_qr_sweep(pool, feature_cols, statistic_names, cells, alpha_levels, qr_cfg, sizes, n_reps,
                 predictions_path, per_level, seed=0, n_jobs=1, logger=None, tuned=None, write_path=None):
    """Train and evaluate QR for every (size, replicate, statistic) not yet in ``predictions_path`` (or
    any of its parts, see ``read_parts``); new rows go to ``write_path`` (default predictions_path).

    The subsample for (n, rep) is the same for every statistic (``subsample``), so the statistics are
    compared on identical training sets. Sizes larger than the pool are skipped. ``tuned``: {(n_train,
    statistic): hyperparameters} from ``best_params``; fits without an entry are skipped (logged).
    Jobs run in parallel (CatBoost single-threaded), and their rows are appended as each batch finishes."""
    write_path = write_path or predictions_path
    os.makedirs(os.path.dirname(write_path) or ".", exist_ok=True)
    prev = read_parts(predictions_path)
    done = set()
    if len(prev):
        prev = prev[prev["method"] == "QR"]
        done = set(zip(prev["n_train"].astype(int), prev["rep"].astype(int), prev["statistic"]))
    X_all = pool[feature_cols].to_numpy(dtype=float)
    X_eval = cells[feature_cols].to_numpy(dtype=float)
    sizes = [n for n in sizes if n <= len(pool)]
    jobs = [(n, r, name) for n in sizes for r in range(n_reps) for name in statistic_names
            if (n, r, name) not in done]
    if tuned is not None:
        missing = sorted({(n, name) for n, _, name in jobs if (n, name) not in tuned})
        if missing and logger:
            logger.warning(f"QR sweep: no tuned hyperparameters for {len(missing)} (size, statistic) pairs "
                           f"(e.g. {missing[:3]}); those fits are skipped -- run the tune stage first.")
        jobs = [(n, r, name) for n, r, name in jobs if (n, name) in tuned]
    if logger:
        logger.info(f"QR sweep: sizes {sizes} x {n_reps} reps x {len(statistic_names)} statistics; "
                    f"{len(jobs)} fits to run ({len(done)} already recorded).")
    batch = max(1, n_jobs) * 4
    algorithm, algorithm_kwargs = qr_cfg["algorithm"], qr_cfg.get("algorithm_kwargs", {}) or {}
    with Parallel(n_jobs=n_jobs, backend="loky") as parallel:
        for start in range(0, len(jobs), batch):
            chunk = jobs[start:start + batch]
            results = parallel(
                delayed(_qr_job)(n, r, name, pool[f"{name}_value"].to_numpy(dtype=float), X_all, X_eval,
                                 alpha_levels, algorithm, algorithm_kwargs, per_level, seed,
                                 None if tuned is None else tuned[(n, name)])
                for n, r, name in chunk)
            _append_rows(write_path, [row for rows in results for row in rows])
            if logger:
                logger.info(f"QR sweep: {start + len(chunk)}/{len(jobs)} fits done "
                            f"(last: n={chunk[-1][0]}, rep={chunk[-1][1]}).")


# --- hyperparameter tuning (cross-validated, on replicate 0's training set) --------------------------

TUNE_COLUMNS = ["n_train", "statistic", "sigma", "candidate", "fold", "params", "loss", "n_val"]


def candidate_params(cv_cfg):
    """The algorithm defaults plus the n_iter hyperparameter candidates of ``cv_cfg["params"]`` ({name: {"choice": [...]} |
    {"loguniform": [lo, hi]} | {"uniform": [lo, hi]}}), drawn once with ``cv_cfg["seed"]`` and shared by
    every (size, statistic), so the selections are comparable across sizes."""
    from scipy import stats
    from sklearn.model_selection import ParameterSampler
    dists = {}
    for name, spec in cv_cfg["params"].items():
        (kind, val), = spec.items()
        dists[name] = {"choice": lambda v: list(v), "loguniform": lambda v: stats.loguniform(*v),
                       "uniform": lambda v: stats.uniform(v[0], v[1] - v[0])}[kind](val)
    cands = list(ParameterSampler(dists, n_iter=cv_cfg["n_iter"], random_state=cv_cfg.get("seed", 0)))
    cands = [{k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()} for c in cands]
    # Candidate 0 is the algorithm's defaults ({}), so the selection is never worse than an untuned fit in CV.
    return ([{}] if cv_cfg.get("include_default", True) else []) + cands


def _tune_job(n_train, name, l_i, cand, params, fold, n_folds, y_all, X_all, alpha_levels, algorithm,
              algorithm_kwargs, per_level, seed):
    """Pinball loss of one candidate on one validation fold of replicate 0's training set. l_i: the level
    index (per_level), or None (one multi-quantile model, loss averaged over the levels)."""
    import json
    from sklearn.model_selection import KFold
    from nsbi_common_utils.quantile_regression import multi_quantile_mean_pinball_loss
    idx = subsample(len(y_all), n_train, 0, seed)
    y, X = y_all[idx], X_all[idx]
    ok = np.isfinite(y)
    y, X = y[ok], X[ok]
    tr, va = list(KFold(n_folds, shuffle=True, random_state=(seed * 1_000_003 + n_train) % 2**31).split(X))[fold]
    kw = {**_base_kwargs(algorithm, algorithm_kwargs), **params}
    alpha = float(alpha_levels[l_i]["alpha"]) if l_i is not None else [float(l["alpha"]) for l in alpha_levels]
    model = train_qr_algorithm(test_statistics=y[tr], parameters=X[tr], algorithm=algorithm, alpha=alpha,
                               param_dim=X.shape[1], algorithm_kwargs=kw)
    pred = np.asarray(model.predict(X[va]), dtype=float)
    pred = pred.reshape(-1) if l_i is not None else pred.reshape(len(va), len(alpha_levels))
    return {"n_train": n_train, "statistic": name, "sigma": alpha_levels[l_i]["sigma"] if l_i is not None else np.nan,
            "candidate": cand, "fold": fold, "params": json.dumps(params, sort_keys=True),
            "loss": float(multi_quantile_mean_pinball_loss(y[va], pred, alpha)), "n_val": len(va)}


def run_tuning(pool, feature_cols, statistic_names, alpha_levels, qr_cfg, sizes, cv_cfg, tuning_path, per_level,
               seed=0, n_jobs=1, logger=None, write_path=None):
    """Cross-validate every candidate of ``candidate_params(cv_cfg)`` (``cv_cfg["n_folds"]``-fold, pinball
    loss) on replicate 0's training set of each size, per statistic (and per level if per_level). One job
    per (size, statistic, level, candidate, fold), so large sizes spread over all workers; resumes from
    ``tuning_path`` and its parts, appends to ``write_path`` (default tuning_path)."""
    write_path = write_path or tuning_path
    os.makedirs(os.path.dirname(write_path) or ".", exist_ok=True)
    cands = candidate_params(cv_cfg)
    n_folds = int(cv_cfg.get("n_folds", 5))
    prev = read_parts(tuning_path)
    done = set()
    if len(prev):
        done = set(zip(prev["n_train"].astype(int), prev["statistic"],
                       prev["sigma"].fillna(-1).astype(int), prev["candidate"].astype(int), prev["fold"].astype(int)))
    X_all = pool[feature_cols].to_numpy(dtype=float)
    sizes = [n for n in sizes if n <= len(pool)]
    levels = list(range(len(alpha_levels))) if per_level else [None]
    sig = lambda l_i: alpha_levels[l_i]["sigma"] if l_i is not None else -1
    # Largest sizes first: they dominate the cost, so the run's tail is cheap jobs.
    jobs = [(n, name, l_i, c, f) for n in sorted(sizes, reverse=True) for name in statistic_names for l_i in levels
            for c in range(len(cands)) for f in range(n_folds) if (n, name, sig(l_i), c, f) not in done]
    if logger:
        logger.info(f"QR tuning: sizes {sizes} x {len(statistic_names)} statistics x {len(levels)} level group(s) x "
                    f"{len(cands)} candidates x {n_folds} folds; {len(jobs)} fits to run ({len(done)} recorded).")
    batch = max(1, n_jobs) * 2
    algorithm, algorithm_kwargs = qr_cfg["algorithm"], qr_cfg.get("algorithm_kwargs", {}) or {}
    with Parallel(n_jobs=n_jobs, backend="loky") as parallel:
        for start in range(0, len(jobs), batch):
            chunk = jobs[start:start + batch]
            rows = parallel(
                delayed(_tune_job)(n, name, l_i, c, cands[c], f, n_folds, pool[f"{name}_value"].to_numpy(dtype=float),
                                   X_all, alpha_levels, algorithm, algorithm_kwargs, per_level, seed)
                for n, name, l_i, c, f in chunk)
            _append_rows(write_path, rows, TUNE_COLUMNS)
            if logger:
                logger.info(f"QR tuning: {start + len(chunk)}/{len(jobs)} fits done (last: n={chunk[-1][0]}).")


def best_params(tuning, alpha_levels, per_level, n_folds):
    """{(n_train, statistic): params} -- per_level: a list of per-level dicts -- choosing for each the
    candidate with the lowest mean validation loss over folds; only (size, statistic[, level]) groups whose
    every candidate has all n_folds folds count. Also returns the table of choices."""
    import json
    t = tuning.copy()
    t["sigma"] = t["sigma"].fillna(-1).astype(int)
    agg = t.groupby(["n_train", "statistic", "sigma", "candidate"]).agg(
        params=("params", "first"), loss=("loss", "mean"), n_folds=("fold", "nunique")).reset_index()
    complete = agg.groupby(["n_train", "statistic", "sigma"]).filter(
        lambda g: (g["n_folds"] == n_folds).all())
    choice = complete.loc[complete.groupby(["n_train", "statistic", "sigma"])["loss"].idxmin()].reset_index(drop=True)
    choice = choice.rename(columns={"loss": "cv_loss"})
    tuned = {}
    sigmas = [lvl["sigma"] for lvl in alpha_levels]
    for (n, name), g in choice.groupby(["n_train", "statistic"]):
        by_sigma = {int(r.sigma): json.loads(r.params) for r in g.itertuples()}
        if per_level:
            if all(s in by_sigma for s in sigmas):
                tuned[(int(n), name)] = [by_sigma[s] for s in sigmas]
        elif -1 in by_sigma:
            tuned[(int(n), name)] = by_sigma[-1]
    choice["sigma"] = choice["sigma"].replace(-1, np.nan)
    return tuned, choice


def asymptotic_rows(method, estimates, alpha_levels):
    """{statistic: {alpha: array over cells}} -> prediction rows for a fixed (size-free) method."""
    rows = []
    for name, by_alpha in estimates.items():
        for lvl in alpha_levels:
            for cell, value in enumerate(np.atleast_1d(by_alpha[float(lvl["alpha"])])):
                rows.append({"method": method, "n_train": np.nan, "rep": np.nan, "statistic": name,
                             "sigma": lvl["sigma"], "alpha": lvl["alpha"], "cell": cell, "estimate": float(value)})
    return rows


def error_table(predictions, mcq):
    """Set-level relative MSE per (method, n_train, rep, statistic, sigma), plus the MC floor."""
    merged = predictions.merge(mcq[["cell", "statistic", "sigma", "q_mc", "se_mc"]],
                               on=["cell", "statistic", "sigma"], how="inner")
    merged["sq_err"] = (merged["estimate"] - merged["q_mc"]) ** 2
    merged["q2"] = merged["q_mc"] ** 2
    merged["se2"] = merged["se_mc"] ** 2
    keys = ["method", "n_train", "rep", "statistic", "sigma"]
    g = merged.groupby(keys, dropna=False)
    out = g.agg(mse=("sq_err", "mean"), mean_q2=("q2", "mean"), mean_se2=("se2", "mean"),
                n_cells=("cell", "nunique")).reset_index()
    out["rel_mse"] = out["mse"] / out["mean_q2"]
    out["rel_floor"] = out["mean_se2"] / out["mean_q2"]
    return out


def summarize_errors(errors):
    """Size-dependent methods (finite n_train: QR, IQN arms): median and quartiles of rel_mse over
    replicates per (method, statistic, sigma, n_train); fixed methods as they are. Columns method,
    statistic, sigma, n_train, n_reps, rel_mse (median), q25, q75, rel_floor."""
    sized = errors["n_train"].notna()
    qr_sum = errors[sized].groupby(["method", "statistic", "sigma", "n_train"]).agg(
        n_reps=("rel_mse", "size"), rel_mse=("rel_mse", "median"),
        q25=("rel_mse", lambda v: np.quantile(v, 0.25)), q75=("rel_mse", lambda v: np.quantile(v, 0.75)),
        rel_floor=("rel_floor", "first")).reset_index()
    fixed = errors[~sized].assign(n_reps=1, q25=np.nan, q75=np.nan)
    cols = ["method", "statistic", "sigma", "n_train", "n_reps", "rel_mse", "q25", "q75", "rel_floor"]
    return pd.concat([qr_sum[cols], fixed[cols]], ignore_index=True)


def figure_data(summary, errors, mcq, experiment):
    """One self-contained table with everything plot_error_vs_size draws, per (method, statistic, sigma,
    n_train): the median and quartiles over replicates (QR, IQN) or the single value (Wilks, C_S), each
    replicate's value (rel_mse_rep{r}), the MC noise floor, the focus std / df parsed from the name, the
    level alpha, and the number of cells and MC toys per cell behind each error."""
    from .cutoff_comparison import parse_focus_name
    out = summary.copy()
    sized = errors[errors["n_train"].notna()]
    if len(sized):
        reps = (sized.pivot_table(index=["method", "statistic", "sigma", "n_train"], columns="rep", values="rel_mse")
                .rename(columns=lambda r: f"rel_mse_rep{int(r)}").reset_index())
        out = out.merge(reps, on=["method", "statistic", "sigma", "n_train"], how="left")
    rep_cols = sorted((c for c in out if c.startswith("rel_mse_rep")), key=lambda c: int(c[len("rel_mse_rep"):]))
    ncell = errors.groupby(["method", "statistic", "sigma"])["n_cells"].max().rename("n_cells").reset_index()
    nmc = mcq.groupby(["statistic", "sigma"]).agg(alpha=("alpha", "first"), n_mc_toys_per_cell=("n_toys", "min")).reset_index()
    out = out.merge(ncell, on=["method", "statistic", "sigma"], how="left").merge(nmc, on=["statistic", "sigma"], how="left")
    focus = [parse_focus_name(n) for n in out["statistic"]]
    out["focus_std"] = [f[0] for f in focus]
    out["focus_df"] = [f[1] for f in focus]
    out.insert(0, "experiment", experiment)
    out = out.rename(columns={"rel_mse": "rel_mse_median", "q25": "rel_mse_q25", "q75": "rel_mse_q75",
                              "rel_floor": "rel_mse_mc_floor"})
    cols = ["experiment", "method", "statistic", "focus_std", "focus_df", "sigma", "alpha", "n_train", "n_reps",
            "rel_mse_median", "rel_mse_q25", "rel_mse_q75", *rep_cols, "rel_mse_mc_floor", "n_cells",
            "n_mc_toys_per_cell"]
    return out[cols].sort_values(["method", "statistic", "sigma", "n_train"], na_position="first").reset_index(drop=True)


def plot_error_vs_size(summary, statistic_names, sigma, path, title, curves=None):
    """One panel per statistic (LRS row, then FTS with rows = focus std, columns = focus df). ``curves``:
    {size-dependent method: {"color", "marker", "label"}} drawn as median + IQR band vs. n (default: QR
    alone); the fixed methods (no n_train) as horizontal lines."""
    curves = curves or {"QR": {"color": QR_STYLE["color"], "marker": "o", "label": "QR (median, IQR over replicates)"}}
    band_alpha = 0.2 if len(curves) == 1 else 0.12
    fts = [n for n in statistic_names if np.isfinite(parse_focus_name(n)[0])]
    std_df = {n: parse_focus_name(n) for n in fts}
    stds = sorted({s for s, _ in std_df.values()})
    dfs = sorted({d for _, d in std_df.values()})
    others = [n for n in statistic_names if n not in fts]
    nrows, ncols = len(others) + len(stds), max(len(dfs), 1)
    slots = {n: (i, 0) for i, n in enumerate(others)}
    slots.update({n: (len(others) + stds.index(s), dfs.index(d)) for n, (s, d) in std_df.items()})
    sel = summary[(summary["sigma"] == sigma) & (summary["method"].isin(curves) | summary["n_train"].isna())]
    with plt.style.context("default"):
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.5 * nrows), squeeze=False, sharex=True)
        for ax in axes.flat:
            ax.set_visible(False)
        fixed_used = set()
        for name, (r, c) in slots.items():
            ax = axes[r, c]
            ax.set_visible(True)
            _style_axis(ax)
            s = sel[sel["statistic"] == name]
            values = s[["rel_mse", "q25", "q75", "rel_floor"]].to_numpy(dtype=float).ravel()
            values = values[np.isfinite(values) & (values > 0)]
            lo, hi = (values.min() / 2.5, values.max() * 2.5) if len(values) else (1e-4, 1.0)
            ax.set_ylim(lo, hi)
            floor = float(s["rel_floor"].iloc[0]) if len(s) else np.nan
            if np.isfinite(floor) and floor > lo:
                ax.axhspan(lo, floor, color=MC_COLOR, alpha=0.12, linewidth=0)
            for method, style in curves.items():
                qr = s[s["method"] == method].sort_values("n_train")
                if len(qr):
                    ax.fill_between(qr["n_train"], qr["q25"], qr["q75"], color=style["color"], alpha=band_alpha,
                                    linewidth=0)
                    ax.plot(qr["n_train"], qr["rel_mse"], color=style["color"], marker=style.get("marker", "o"),
                            markersize=3, linewidth=1.4)
            for method, row in s[s["n_train"].isna()].set_index("method").iterrows():
                style = ASYMPTOTIC_STYLE.get(method, {"color": MUTED, "linestyle": "--"})
                ax.axhline(row["rel_mse"], color=style["color"], linestyle=style["linestyle"], linewidth=1.4)
                fixed_used.add(method)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(name, fontsize=9)
            if c == 0:
                ax.set_ylabel("RelMSE vs. MC", fontsize=8)
            if r == nrows - 1 or (r == nrows - 2 and not axes[r + 1, c].get_visible()):
                ax.set_xlabel("QR training toys", fontsize=8)
            ax.tick_params(labelbottom=True)
        handles = [Line2D([], [], color=style["color"], marker=style.get("marker", "o"), markersize=3, linewidth=1.4,
                          label=style["label"]) for style in curves.values()]
        handles += [Line2D([], [], color=ASYMPTOTIC_STYLE[m]["color"], linestyle=ASYMPTOTIC_STYLE[m]["linestyle"],
                           linewidth=1.4, label={"Wilks": "Wilks (LRS)", "C_S": r"$C_S$, Asimov width (FTS)"}[m])
                    for m in ("Wilks", "C_S") if m in fixed_used]
        handles.append(Patch(color=MC_COLOR, alpha=0.12, label="MC quantile noise floor"))
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / fig.get_figheight()))
        fig.suptitle(title, fontsize=11, y=1 - 0.1 / fig.get_figheight(), va="top")
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8, frameon=False,
                   bbox_to_anchor=(0.5, 1 - 0.45 / fig.get_figheight()))
        _save(fig, path)
