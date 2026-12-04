"""Critical-value error of an implicit quantile network (IQN, ``nsbi_common_utils.iqn``) as a function of
its training-set size: the IQN counterpart of ``qr_size_study`` (CatBoost), on the same pool subsamples
(``qr_size_study.subsample``, same seed), cells and MC truth, so every IQN fit is paired with the CatBoost
fit of the same (n, rep, statistic).

Example-agnostic part of the examples' ``scripts/iqn_size_vs_asymptotic.py`` (``run_study``):

* ``run_iqn_tuning`` / ``best_iqn_params``: per (n, statistic) -- and (n, SHARED) for the shared arm --
  random search over ``cv.params`` (``qr_size_study.candidate_params``, defaults first) on replicate 0's
  training set: each candidate trained on a train split with early stopping on the validation pinball loss
  at the alpha levels (``cv.n_folds`` = 1: one ``val_frac`` holdout; > 1: K-fold, best epochs = median
  over folds). The choice also fixes the training length (``epochs``) of the refits.
* ``run_iqn_sweep``: every ablation arm (``ARMS``) at every (n, rep, statistic), predicted at each cell's
  true parameters -> long CSV in ``qr_size_study.PRED_COLUMNS`` format, method "IQN:<arm>"; plus a fit log
  (wall time, training length, final train loss). Resumes per (method, n, rep, statistic).
* ``ablation_table`` / ``plot_ablation``: each arm (and CatBoost) against the IQN baseline, paired on the
  same training sets: log relMSE ratio over (rep x statistic) pairs, its geometric mean, quartiles, a
  Wilcoxon signed-rank p-value, and the quantile-crossing rate.
* ``plot_tuned_params``: the selected hyperparameters vs. n.

Ablation arms (one factor changed from ``baseline`` at every n):

  baseline    tuned per (n, statistic); refit on all n rows for the tuned number of epochs
  untuned     the config defaults at every n, for a fixed ``untuned_steps`` gradient steps
  huber       quantile-Huber loss (kappa = defaults.huber_kappa, standardized units) instead of pinball
  holdout_es  tuned, but ``val_frac`` of the n rows held out for early stopping instead of the refit
  monotone    tuned, with the non-crossing (monotone in tau) head
  ensemble    mean prediction of ``n_ensemble`` baseline fits with different seeds
  shared      one network for all statistics (one output each) per (n, rep), tuned as (n, SHARED)
"""

import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
from joblib import Parallel, delayed

from nsbi_common_utils.qr_size_study import (
    PRED_COLUMNS, subsample, candidate_params, read_parts, _append_rows,
)
from nsbi_common_utils.cutoff_comparison import MC_COLOR, MUTED, _style_axis, _save

SHARED = "__shared__"
ARMS = ["baseline", "untuned", "huber", "holdout_es", "monotone", "ensemble", "shared"]
TUNED_ARMS = {"baseline", "huber", "holdout_es", "monotone", "ensemble"}
TUNE_COLUMNS = ["n_train", "statistic", "candidate", "fold", "params", "loss", "epochs", "seconds", "n_train_split",
                "n_val", "device"]
FIT_LOG_COLUMNS = ["method", "n_train", "rep", "statistic", "seconds", "epochs", "steps", "train_loss", "device"]
# Not hyperparameters of IQNRegressor: study-level settings in the ``defaults`` block.
_STUDY_KEYS = {"untuned_steps", "n_ensemble"}

ARM_STYLE = {
    "IQN:baseline":   {"color": "#2a78d6", "marker": "o", "label": "IQN (tuned per n)"},
    "IQN:untuned":    {"color": "#eb6834", "marker": "s", "label": "IQN, untuned"},
    "IQN:huber":      {"color": "#8b5cd6", "marker": "^", "label": "IQN, quantile-Huber loss"},
    "IQN:holdout_es": {"color": "#eda100", "marker": "v", "label": "IQN, held-out early stopping"},
    "IQN:monotone":   {"color": "#d63a7e", "marker": "D", "label": "IQN, non-crossing head"},
    "IQN:ensemble":   {"color": "#0d366b", "marker": "P", "label": "IQN, seed ensemble"},
    "IQN:shared":     {"color": "#6b8e23", "marker": "X", "label": "IQN, shared over statistics"},
    "QR":             {"color": "#1baf7a", "marker": "o", "label": "CatBoost (defaults)"},
    "QR:cv":          {"color": "#52514e", "marker": "o", "label": "CatBoost (CV-tuned)"},
}


def _alphas(alpha_levels):
    return [float(lvl["alpha"]) for lvl in alpha_levels]


def _hyper(defaults, params, alpha_levels, device, seed):
    """IQNRegressor kwargs: defaults < params, plus the evaluation levels, device and seed."""
    kw = {k: v for k, v in {**defaults, **params}.items() if k not in _STUDY_KEYS}
    return {**kw, "eval_alphas": _alphas(alpha_levels), "device": device, "seed": int(seed)}


def _targets(pool, statistic, statistic_names):
    """(n,) values of one statistic, or (n, n_statistics) for SHARED."""
    if statistic == SHARED:
        return pool[[f"{name}_value" for name in statistic_names]].to_numpy(dtype=float)
    return pool[f"{statistic}_value"].to_numpy(dtype=float)


def _finite_rows(y):
    return np.isfinite(y) if y.ndim == 1 else np.isfinite(y).any(1)


def _seed(*key):
    return int(np.random.default_rng([abs(int(k)) for k in key]).integers(2**31))


def _holdout(n, val_frac, seed):
    perm = np.random.default_rng(seed).permutation(n)
    n_val = max(1, int(round(val_frac * n)))
    return perm[n_val:], perm[:n_val]


def _run(fn, jobs, n_jobs, on_batch, batch):
    """fn(*job) for every job: in-process when n_jobs == 1 (one GPU, or debugging), else joblib workers
    (CPU, one torch thread each); ``on_batch(start, chunk, results)`` after each batch."""
    if n_jobs == 1:
        for start in range(0, len(jobs), batch):
            chunk = jobs[start:start + batch]
            on_batch(start, chunk, [fn(*job) for job in chunk])
        return
    with Parallel(n_jobs=n_jobs, backend="loky") as parallel:
        for start in range(0, len(jobs), batch):
            chunk = jobs[start:start + batch]
            on_batch(start, chunk, parallel(delayed(_single_thread)(fn, *job) for job in chunk))


def _single_thread(fn, *args):
    import torch
    torch.set_num_threads(1)
    return fn(*args)


# --- tuning ------------------------------------------------------------------------------------------

def _tune_job(n_train, statistic, cand, params, fold, y_all, X_all, alpha_levels, defaults, cv_cfg, seed, device):
    from sklearn.model_selection import KFold
    from nsbi_common_utils.iqn import IQNRegressor
    idx = subsample(len(X_all), n_train, 0, seed)
    X, y = X_all[idx], y_all[idx]
    ok = _finite_rows(y)
    X, y = X[ok], y[ok]
    n_folds = int(cv_cfg.get("n_folds", 1))
    split_seed = (seed * 1_000_003 + n_train) % 2**31
    if n_folds > 1:
        tr, va = list(KFold(n_folds, shuffle=True, random_state=split_seed).split(X))[fold]
    else:
        tr, va = _holdout(len(X), float(cv_cfg.get("val_frac", 0.2)), split_seed)
    kw = _hyper(defaults, params, alpha_levels, device, _seed(seed, n_train, cand, fold))
    kw["batch_size"] = min(int(kw["batch_size"]), len(tr))
    t0 = time.time()
    model = IQNRegressor(**{k: v for k, v in kw.items() if k != "epochs"}).fit(X[tr], y[tr], X[va], y[va])
    return {"n_train": n_train, "statistic": statistic, "candidate": cand, "fold": fold,
            "params": json.dumps(params, sort_keys=True), "loss": model.best_val_loss_,
            "epochs": model.best_epochs_, "seconds": time.time() - t0, "n_train_split": len(tr), "n_val": len(va),
            "device": model.device}


def run_iqn_tuning(pool, feature_cols, statistic_names, alpha_levels, iqn_cfg, sizes, tuning_path, seed=0,
                   shared=True, n_jobs=1, device="auto", logger=None, write_path=None):
    """Score every candidate of ``candidate_params(iqn_cfg["cv"])`` per (size, statistic[, SHARED], fold)
    not yet in ``tuning_path`` (or its parts); append to ``write_path`` (default tuning_path)."""
    write_path = write_path or tuning_path
    os.makedirs(os.path.dirname(write_path) or ".", exist_ok=True)
    cv_cfg, defaults = iqn_cfg["cv"], iqn_cfg.get("defaults", {}) or {}
    cands = candidate_params(cv_cfg)
    n_folds = max(1, int(cv_cfg.get("n_folds", 1)))
    prev = read_parts(tuning_path)
    done = set()
    if len(prev):
        done = set(zip(prev["n_train"].astype(int), prev["statistic"], prev["candidate"].astype(int),
                       prev["fold"].astype(int)))
    X_all = pool[feature_cols].to_numpy(dtype=float)
    sizes = [n for n in sizes if n <= len(pool)]
    targets = list(statistic_names) + ([SHARED] if shared else [])
    # Largest sizes first: they dominate the cost, so the run's tail is cheap jobs.
    jobs = [(n, t, c, f) for n in sorted(sizes, reverse=True) for t in targets for c in range(len(cands))
            for f in range(n_folds) if (n, t, c, f) not in done]
    if logger:
        logger.info(f"IQN tuning: sizes {sizes} x {len(targets)} targets x {len(cands)} candidates x {n_folds} "
                    f"fold(s); {len(jobs)} fits to run ({len(done)} recorded).")
    ys = {t: _targets(pool, t, statistic_names) for t in targets}

    def on_batch(start, chunk, rows):
        _append_rows(write_path, rows, TUNE_COLUMNS)
        if logger:
            logger.info(f"IQN tuning: {start + len(chunk)}/{len(jobs)} fits done (last: n={chunk[-1][0]}, "
                        f"{chunk[-1][1]}, {rows[-1]['seconds']:.0f} s).")

    args = [(n, t, c, cands[c], f, ys[t], X_all, alpha_levels, defaults, cv_cfg, seed, device) for n, t, c, f in jobs]
    _run(_tune_job, args, n_jobs, on_batch, batch=max(1, n_jobs) * 2)


def best_iqn_params(tuning, n_folds):
    """{(n_train, statistic): params + {"epochs": median best epochs over folds}}, choosing for each the
    candidate with the lowest mean validation loss; only (size, statistic) groups whose every candidate has
    all n_folds folds count. Also returns the table of choices."""
    agg = tuning.groupby(["n_train", "statistic", "candidate"]).agg(
        params=("params", "first"), loss=("loss", "mean"), epochs=("epochs", "median"),
        seconds=("seconds", "sum"), n_folds=("fold", "nunique")).reset_index()
    complete = agg.groupby(["n_train", "statistic"]).filter(lambda g: (g["n_folds"] == n_folds).all())
    if not len(complete):
        return {}, complete.rename(columns={"loss": "cv_loss"})
    choice = complete.loc[complete.groupby(["n_train", "statistic"])["loss"].idxmin()].reset_index(drop=True)
    choice = choice.rename(columns={"loss": "cv_loss"})
    tuned = {(int(r.n_train), r.statistic): {**json.loads(r.params), "epochs": float(r.epochs)}
             for r in choice.itertuples()}
    return tuned, choice


# --- sweep -------------------------------------------------------------------------------------------

def _fit_arm(arm, X, y, X_eval, alpha_levels, defaults, tuned, cv_cfg, seed, device):
    """One arm's fit(s) on (X, y) -> (predictions (len(X_eval), n_levels[, n_outputs]), fit-log fields)."""
    from nsbi_common_utils.iqn import IQNRegressor
    ok = _finite_rows(y)
    X, y = X[ok], y[ok]
    alphas = _alphas(alpha_levels)
    t0 = time.time()
    if arm == "untuned":
        steps = int(defaults.get("untuned_steps", 20000))
        kw = _hyper(defaults, {}, alpha_levels, device, seed)
        kw["batch_size"] = min(int(kw["batch_size"]), len(X))
        kw.update(epochs=0, min_steps=steps)  # exactly ``steps`` gradient steps at every n
        models = [IQNRegressor(**kw).fit(X, y)]
    elif arm == "holdout_es":
        kw = _hyper(defaults, {k: v for k, v in tuned.items() if k != "epochs"}, alpha_levels, device, seed)
        tr, va = _holdout(len(X), float(cv_cfg.get("val_frac", 0.2)), seed)
        kw["batch_size"] = min(int(kw["batch_size"]), len(tr))
        models = [IQNRegressor(**kw).fit(X[tr], y[tr], X[va], y[va])]
    else:
        params = dict(tuned)
        if arm == "huber":
            params["loss"] = "huber"
        elif arm == "monotone":
            params["monotone"] = True
        seeds = [seed + k for k in range(int(defaults.get("n_ensemble", 5)))] if arm == "ensemble" else [seed]
        models = []
        for s in seeds:
            kw = _hyper(defaults, params, alpha_levels, device, s)
            kw["batch_size"] = min(int(kw["batch_size"]), len(X))
            models.append(IQNRegressor(**kw).fit(X, y))
    pred = np.mean([m.predict(X_eval, alphas) for m in models], axis=0)
    log = {"seconds": time.time() - t0, "epochs": float(np.mean([m.best_epochs_ for m in models])),
           "steps": int(sum(m.n_steps_ for m in models)), "train_loss": float(np.mean([m.train_loss_ for m in models])),
           "device": models[0].device}
    return pred, log


def _sweep_job(arm, n_train, rep, target, y_all, X_all, X_eval, alpha_levels, defaults, tuned, cv_cfg, seed,
               statistic_names, device):
    idx = subsample(len(X_all), n_train, rep, seed)
    s_i = -1 if target == SHARED else statistic_names.index(target)
    pred, log = _fit_arm(arm, X_all[idx], y_all[idx], X_eval, alpha_levels, defaults, tuned, cv_cfg,
                         _seed(seed, n_train, rep, s_i, ARMS.index(arm)), device)
    method = f"IQN:{arm}"
    names = statistic_names if target == SHARED else [target]
    pred = pred.reshape(len(X_eval), len(alpha_levels), len(names))
    rows = [{"method": method, "n_train": n_train, "rep": rep, "statistic": name, "sigma": lvl["sigma"],
             "alpha": lvl["alpha"], "cell": cell, "estimate": float(pred[cell, l_i, k])}
            for k, name in enumerate(names) for l_i, lvl in enumerate(alpha_levels) for cell in range(len(X_eval))]
    return rows, {"method": method, "n_train": n_train, "rep": rep, "statistic": target, **log}


def run_iqn_sweep(pool, feature_cols, statistic_names, cells, alpha_levels, iqn_cfg, sizes, n_reps, arms, tuned,
                  predictions_path, fit_log_path, seed=0, n_jobs=1, device="auto", logger=None, write_path=None,
                  fit_log_write_path=None):
    """Fit and evaluate every arm at every (size, replicate, statistic) not yet in ``predictions_path`` (or
    its parts); new rows go to ``write_path`` (default predictions_path), fit logs to fit_log_write_path.
    ``tuned``: {(n_train, statistic or SHARED): params} from ``best_iqn_params``; tuned arms without an
    entry are skipped (logged)."""
    write_path = write_path or predictions_path
    fit_log_write_path = fit_log_write_path or fit_log_path
    os.makedirs(os.path.dirname(write_path) or ".", exist_ok=True)
    defaults, cv_cfg = iqn_cfg.get("defaults", {}) or {}, iqn_cfg.get("cv", {}) or {}
    prev = read_parts(predictions_path)
    done = set(zip(prev["method"], prev["n_train"].astype(int), prev["rep"].astype(int), prev["statistic"])) \
        if len(prev) else set()
    X_all = pool[feature_cols].to_numpy(dtype=float)
    X_eval = cells[feature_cols].to_numpy(dtype=float)
    sizes = [n for n in sizes if n <= len(pool)]
    jobs, missing = [], set()
    # Largest sizes first (see run_iqn_tuning); within a size, replicate-major so a partial run still has
    # every arm at the first replicates.
    for n in sorted(sizes, reverse=True):
        for r in range(n_reps):
            for arm in arms:
                targets = [SHARED] if arm == "shared" else statistic_names
                for t in targets:
                    names = statistic_names if t == SHARED else [t]
                    if all((f"IQN:{arm}", n, r, name) in done for name in names):
                        continue
                    if arm != "untuned" and (n, t) not in tuned:
                        missing.add((arm, n, t))
                        continue
                    jobs.append((arm, n, r, t))
    if missing and logger:
        logger.warning(f"IQN sweep: no tuned hyperparameters for {len(missing)} (arm, size, statistic) "
                       f"combinations (e.g. {sorted(missing)[:3]}); skipped -- run the tune stage first.")
    if logger:
        logger.info(f"IQN sweep: arms {arms}, sizes {sizes} x {n_reps} reps; {len(jobs)} fits to run "
                    f"({len(done)} (method, size, rep, statistic) already recorded).")
    ys = {t: _targets(pool, t, statistic_names) for t in set(j[3] for j in jobs)}

    def on_batch(start, chunk, results):
        _append_rows(write_path, [row for rows, _ in results for row in rows])
        _append_rows(fit_log_write_path, [log for _, log in results], FIT_LOG_COLUMNS)
        if logger:
            last = results[-1][1]
            logger.info(f"IQN sweep: {start + len(chunk)}/{len(jobs)} fits done (last: {last['method']}, "
                        f"n={last['n_train']}, rep={last['rep']}, {last['seconds']:.0f} s).")

    args = [(arm, n, r, t, ys[t], X_all, X_eval, alpha_levels, defaults, tuned.get((n, t), {}), cv_cfg, seed,
             list(statistic_names), device) for arm, n, r, t in jobs]
    _run(_sweep_job, args, n_jobs, on_batch, batch=max(1, n_jobs) * 2)


# --- analysis ----------------------------------------------------------------------------------------

def crossing_rates(predictions):
    """Fraction of (rep, statistic, cell) where the higher level's estimate is below the lower level's,
    per (method, n_train)."""
    p = predictions[predictions["n_train"].notna()]
    wide = p.pivot_table(index=["method", "n_train", "rep", "statistic", "cell"], columns="alpha", values="estimate")
    if wide.shape[1] < 2:
        return pd.DataFrame(columns=["method", "n_train", "crossing_rate"])
    crossed = (wide.diff(axis=1).iloc[:, 1:] < 0).any(axis=1).rename("crossed").reset_index()
    return crossed.groupby(["method", "n_train"])["crossed"].mean().rename("crossing_rate").reset_index()


def paired_log_ratios(errors, baseline="IQN:baseline"):
    """log(rel_mse_method / rel_mse_baseline) for every size-dependent method, paired on (n_train, rep,
    statistic, sigma) -- the same training subsample (``qr_size_study.subsample``)."""
    sized = errors[errors["n_train"].notna()][["method", "n_train", "rep", "statistic", "sigma", "rel_mse"]]
    base = sized[sized["method"] == baseline].drop(columns="method").rename(columns={"rel_mse": "rel_mse_base"})
    pairs = sized[sized["method"] != baseline].merge(base, on=["n_train", "rep", "statistic", "sigma"], how="inner")
    pairs["log_ratio"] = np.log(pairs["rel_mse"] / pairs["rel_mse_base"])
    return pairs


def ablation_table(errors, predictions, baseline="IQN:baseline"):
    """Per (method, sigma, n_train): number of pairs, geometric-mean relMSE ratio to the baseline, median
    and quartiles of the log ratio, fraction of pairs where the method beats the baseline, Wilcoxon
    signed-rank p-value; plus the crossing rate of method and baseline."""
    from scipy.stats import wilcoxon
    pairs = paired_log_ratios(errors, baseline)

    def stats(g):
        v = g["log_ratio"].to_numpy()
        v = v[np.isfinite(v)]
        p = np.nan
        if len(v) >= 6 and np.any(v != 0):
            p = float(wilcoxon(v).pvalue)
        return pd.Series({"n_pairs": len(v), "geo_mean_ratio": float(np.exp(v.mean())) if len(v) else np.nan,
                          "log_ratio_median": np.median(v) if len(v) else np.nan,
                          "log_ratio_q25": np.quantile(v, 0.25) if len(v) else np.nan,
                          "log_ratio_q75": np.quantile(v, 0.75) if len(v) else np.nan,
                          "frac_better": float(np.mean(v < 0)) if len(v) else np.nan, "wilcoxon_p": p})

    table = pairs.groupby(["method", "sigma", "n_train"]).apply(stats, include_groups=False).reset_index()
    cross = crossing_rates(predictions)
    table = table.merge(cross, on=["method", "n_train"], how="left").merge(
        cross[cross["method"] == baseline].drop(columns="method").rename(columns={"crossing_rate": "baseline_crossing_rate"}),
        on="n_train", how="left")
    return table.sort_values(["sigma", "method", "n_train"]).reset_index(drop=True)


def plot_ablation(table, fit_log, sigma, path, title, baseline="IQN:baseline"):
    """Top: geometric-mean relMSE ratio to the baseline vs. n per method, with the quartiles of the paired
    log ratios as a band (below 1 = better than the baseline). Bottom: median fit time per (n, rep,
    statistic) vs. n for the IQN arms."""
    sel = table[table["sigma"] == sigma]
    methods = [m for m in ARM_STYLE if m in set(sel["method"])]
    with plt.style.context("default"):
        fig, (ax, ax_t) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        for a in (ax, ax_t):
            _style_axis(a)
        ax.axhline(1.0, color=ARM_STYLE[baseline]["color"], linewidth=1.4)
        for m in methods:
            g = sel[sel["method"] == m].sort_values("n_train")
            st = ARM_STYLE[m]
            ax.fill_between(g["n_train"], np.exp(g["log_ratio_q25"]), np.exp(g["log_ratio_q75"]), color=st["color"],
                            alpha=0.12, linewidth=0)
            ax.plot(g["n_train"], g["geo_mean_ratio"], color=st["color"], marker=st["marker"], markersize=3.5,
                    linewidth=1.4, linestyle="--" if m.startswith("QR") else "-")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(f"relMSE / relMSE(IQN tuned), {sigma}$\\sigma$", fontsize=9)
        if fit_log is not None and len(fit_log):
            # Per-statistic cost: the shared arm's one fit covers every statistic.
            fl = fit_log.copy()
            n_stat = fl.loc[fl["statistic"] != SHARED, "statistic"].nunique() or 1
            fl.loc[fl["statistic"] == SHARED, "seconds"] /= n_stat
            med = fl.groupby(["method", "n_train"])["seconds"].median().reset_index()
            for m in [m for m in ARM_STYLE if m in set(med["method"])]:
                g = med[med["method"] == m].sort_values("n_train")
                ax_t.plot(g["n_train"], g["seconds"], color=ARM_STYLE[m]["color"], marker=ARM_STYLE[m]["marker"],
                          markersize=3.5, linewidth=1.4)
            ax_t.set_yscale("log")
        ax_t.set_ylabel("fit time per statistic [s]", fontsize=9)
        ax_t.set_xlabel("training toys", fontsize=9)
        handles = [Line2D([], [], color=ARM_STYLE[baseline]["color"], linewidth=1.4, label=ARM_STYLE[baseline]["label"])]
        handles += [Line2D([], [], color=ARM_STYLE[m]["color"], marker=ARM_STYLE[m]["marker"], markersize=3.5,
                           linewidth=1.4, linestyle="--" if m.startswith("QR") else "-", label=ARM_STYLE[m]["label"])
                    for m in methods]
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(rect=(0, 0, 0.72, 0.97))
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.72, 0.55), fontsize=8, frameon=False)
        _save(fig, path)


def plot_tuned_params(choice, statistic_names, path, title,
                      params=("width", "depth", "lr", "weight_decay", "batch_size", "epochs")):
    """Selected hyperparameters vs. n: one point per statistic (jittered), the shared network's choice
    highlighted, the per-statistic median as a line."""
    c = choice.copy()
    expanded = pd.DataFrame([json.loads(p) for p in c["params"]], index=c.index)
    for k in expanded:
        c[k] = expanded[k]
    params = [p for p in params if p in c]
    rng = np.random.default_rng(0)
    with plt.style.context("default"):
        ncols = 3
        nrows = int(np.ceil(len(params) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False, sharex=True)
        for ax in axes.flat[len(params):]:
            ax.set_visible(False)
        for ax, p in zip(axes.flat, params):
            _style_axis(ax)
            per = c[c["statistic"] != SHARED]
            jitter = np.exp(rng.uniform(-0.08, 0.08, len(per)))
            ax.scatter(per["n_train"] * jitter, per[p], s=8, color=ARM_STYLE["IQN:baseline"]["color"], alpha=0.35,
                       linewidth=0)
            med = per.groupby("n_train")[p].median()
            ax.plot(med.index, med.values, color=ARM_STYLE["IQN:baseline"]["color"], linewidth=1.4)
            sh = c[c["statistic"] == SHARED].sort_values("n_train")
            if len(sh):
                ax.plot(sh["n_train"], sh[p], color=ARM_STYLE["IQN:shared"]["color"], marker="X", markersize=4,
                        linewidth=1.0)
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            if p in ("lr", "weight_decay", "batch_size", "epochs", "width"):
                ax.set_yscale("log")
            ax.set_title(p, fontsize=9)
            ax.set_xlabel("training toys", fontsize=8)
        handles = [Line2D([], [], color=ARM_STYLE["IQN:baseline"]["color"], marker="o", markersize=3, linewidth=1.4,
                          label="per statistic (points), median (line)"),
                   Line2D([], [], color=ARM_STYLE["IQN:shared"]["color"], marker="X", markersize=4, linewidth=1.0,
                          label="shared network")]
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=2, fontsize=8, frameon=False)
        _save(fig, path)


def plot_mse_vs_size(errors, statistic, method, path, title):
    """Absolute MSE against the MC quantiles, mean over cells of (estimate - Q_MC)^2, vs. training size on
    log-log axes for one statistic and one size-dependent method: one panel per level, the method's MSE with a
    fitted power law MSE ~ n^b, the asymptotic cutoff's MSE (Wilks / C_S) as a horizontal line, and the MC
    noise floor mean(se_MC^2) as a band. With several replicates the points are their median."""
    from nsbi_common_utils.qr_size_study import ASYMPTOTIC_STYLE
    e = errors[errors["statistic"] == statistic]
    sigmas = sorted(e["sigma"].unique())
    style = ARM_STYLE.get(method, {"color": "#2a78d6", "marker": "o", "label": method})
    with plt.style.context("default"):
        fig, axes = plt.subplots(1, len(sigmas), figsize=(4.2 * len(sigmas), 3.6), squeeze=False)
        handles = {}
        for ax, sigma in zip(axes[0], sigmas):
            _style_axis(ax)
            es = e[e["sigma"] == sigma]
            m = es[es["method"] == method].groupby("n_train")["mse"].median().sort_index()
            floor = float(es["mean_se2"].iloc[0])
            fixed = es[es["n_train"].isna()]
            values = np.concatenate([m.values, fixed["mse"].to_numpy(), [floor]])
            lo, hi = values[values > 0].min() / 2.5, values.max() * 2.5
            ax.axhspan(lo, floor, color=MC_COLOR, alpha=0.12, linewidth=0)
            handles["floor"] = Patch(color=MC_COLOR, alpha=0.12, label="MC quantile noise floor")
            for row in fixed.itertuples():
                st = ASYMPTOTIC_STYLE.get(row.method, {"color": MUTED, "linestyle": "--"})
                ax.axhline(row.mse, color=st["color"], linestyle=st["linestyle"], linewidth=1.4)
                handles[row.method] = Line2D([], [], color=st["color"], linestyle=st["linestyle"], linewidth=1.4,
                                             label={"Wilks": "Wilks", "C_S": r"$C_S$ (Asimov width)"}.get(row.method, row.method))
            ax.plot(m.index, m.values, color=style["color"], marker=style["marker"], markersize=4, linewidth=1.4)
            handles[method] = Line2D([], [], color=style["color"], marker=style["marker"], markersize=4, linewidth=1.4,
                                     label=style["label"])
            if len(m) >= 2:
                b, a = np.polyfit(np.log(m.index.to_numpy(dtype=float)), np.log(m.values), 1)
                ax.plot(m.index, np.exp(a) * m.index.to_numpy(dtype=float) ** b, color=style["color"], linestyle=":",
                        linewidth=1.2)
                ax.text(0.04, 0.05, f"fit: MSE $\propto n^{{{b:.2f}}}$", transform=ax.transAxes, fontsize=8,
                        color=style["color"])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            ax.set_title(f"{sigma}$\\sigma$ critical value", fontsize=9)
            ax.set_xlabel("training toys", fontsize=8)
        axes[0][0].set_ylabel("MSE vs. MC quantile", fontsize=8)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        fig.legend(handles=list(handles.values()), loc="upper center", bbox_to_anchor=(0.5, 0.92),
                   ncol=len(handles), fontsize=8, frameon=False)
        _save(fig, path)


# --- example driver ----------------------------------------------------------------------------------

def add_arguments(parser):
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--stage", choices=["tune", "fit", "plot", "all"], default="all")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=None,
                        help="Ablation arms for the fit stage (default: iqn_size_study.arms).")
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="Only these training sizes in the tune/fit stages (a host's share of a split run).")
    parser.add_argument("--n_reps", type=int, default=None, help="Override the number of replicates (fit stage).")
    parser.add_argument("--part", type=str, default=None,
                        help="Write this host's tune/fit rows to '<file>_part-PART' (several hosts must not append "
                             "to one CSV over NFS); every stage reads all parts.")
    parser.add_argument("--device", type=str, default=None, help="auto | cpu | cuda | cuda:N (default: config).")
    parser.add_argument("--n_jobs", type=int, default=None,
                        help="Parallel fits (CPU workers, one torch thread each); 1 = in-process, e.g. on a GPU.")
    return parser


def run_study(args, full_config, statistic_names, alpha_levels, cell_cols, cells, pool_path, asymptotic_fn,
              experiment, title, logger):
    """Stages tune / fit / plot of the IQN training-size study for one example. ``asymptotic_fn()`` ->
    {"Wilks": ..., "C_S": ...} as in the examples' ``asymptotic_estimates``; ``title``: figure title prefix."""
    from nsbi_common_utils import qr_size_study
    from nsbi_common_utils.qr_size_study import part_path, size_grid
    from nsbi_common_utils.quantile_regression import _select_n_jobs
    qcfg, icfg = full_config["qr_size_study"], full_config["iqn_size_study"]
    out = icfg["output"]
    # Optional subset of the statistics (e.g. a few focus configurations); every stage, including the shared
    # network's outputs and the error tables, uses only these. Other methods' rows for the rest drop out in
    # error_table's merge with the MC quantiles.
    if icfg.get("statistics"):
        unknown = sorted(set(icfg["statistics"]) - set(statistic_names))
        if unknown:
            raise ValueError(f"iqn_size_study.statistics {unknown} are not train_quantile_regression statistics.")
        statistic_names = [n for n in statistic_names if n in icfg["statistics"]]
    seed = int(icfg.get("seed", qcfg["seed"]))  # qr_size_study's seed: the same subsamples as CatBoost
    sizes = args.sizes or size_grid(icfg.get("sizes", qcfg["sizes"]))
    n_reps = args.n_reps or int(icfg.get("n_reps", qcfg["n_reps"]))
    arms = args.arms or icfg.get("arms", ARMS)
    device = args.device or icfg.get("device", "auto")
    n_jobs = _select_n_jobs(args.n_jobs if args.n_jobs is not None else icfg.get("n_jobs", 1))
    n_folds = max(1, int(icfg["cv"].get("n_folds", 1)))

    pool = None
    if args.stage in ("tune", "fit", "all"):
        pool = pd.read_csv(pool_path).drop_duplicates("sample_index")
        logger.info(f"IQN pool: {len(pool)} rows from {pool_path}")
    if args.stage in ("tune", "all"):
        run_iqn_tuning(pool, cell_cols, statistic_names, alpha_levels, icfg, sizes, out["tuning_path"], seed=seed,
                       shared="shared" in arms, n_jobs=n_jobs, device=device, logger=logger,
                       write_path=part_path(out["tuning_path"], args.part))
    if args.stage in ("fit", "all"):
        tuned, _ = best_iqn_params(read_parts(out["tuning_path"]), n_folds)
        logger.info(f"Tuned hyperparameters for {len(tuned)} (size, statistic) pairs from {out['tuning_path']}[_part-*].")
        run_iqn_sweep(pool, cell_cols, statistic_names, cells, alpha_levels, icfg, sizes, n_reps, arms, tuned,
                      out["predictions_path"], out["fit_log_path"], seed=seed, n_jobs=n_jobs, device=device,
                      logger=logger, write_path=part_path(out["predictions_path"], args.part),
                      fit_log_write_path=part_path(out["fit_log_path"], args.part))
    if args.stage not in ("plot", "all"):
        return

    mc = pd.read_csv(qcfg["output"]["mc_path"]).drop_duplicates("sample_index")
    mcq = qr_size_study.mc_quantiles(mc, cell_cols, statistic_names, alpha_levels, qcfg.get("n_boot", 200), qcfg["seed"])
    if not np.allclose(mcq.drop_duplicates("cell")[cell_cols].to_numpy(), cells[cell_cols].to_numpy()):
        raise ValueError("MC cells do not match the configured grid (partial MC stage?).")
    preds = [read_parts(out["predictions_path"])]
    # CatBoost on the same subsamples (qr_size_vs_asymptotic.py): defaults as "QR", CV-tuned as "QR:cv".
    root, ext = os.path.splitext(qcfg["output"]["predictions_path"])
    for path, label in ((qcfg["output"]["predictions_path"], "QR"), (f"{root}_cv{ext}", "QR:cv")):
        cat = read_parts(path)
        if len(cat):
            preds.append(cat[cat["method"] == "QR"].assign(method=label))
            logger.info(f"CatBoost predictions ({label}): {len(cat)} rows from {path}[_part-*]")
    for method, est in asymptotic_fn().items():
        preds.append(pd.DataFrame(qr_size_study.asymptotic_rows(method, est, alpha_levels)))
    preds = pd.concat(preds, ignore_index=True)
    errors = qr_size_study.error_table(preds, mcq)
    summary = qr_size_study.summarize_errors(errors)
    out_dir = os.path.dirname(out["error_path"])
    os.makedirs(out_dir, exist_ok=True)
    errors.to_csv(out["error_path"].replace(".csv", "_per_rep.csv"), index=False)
    summary.to_csv(out["error_path"], index=False)
    qr_size_study.figure_data(summary, errors, mcq, experiment).to_csv(
        os.path.join(out_dir, "iqn_size_figure_data.csv"), index=False)
    table = ablation_table(errors, preds)
    table.to_csv(os.path.join(out_dir, "iqn_ablation.csv"), index=False)
    fit_log = read_parts(out["fit_log_path"])
    tuning = read_parts(out["tuning_path"])
    if len(tuning):
        _, choice = best_iqn_params(tuning, n_folds)
        choice.to_csv(os.path.join(out_dir, "iqn_tuned_params.csv"), index=False)
        if len(choice):
            path = os.path.join(out["plots_dir"], "iqn_tuned_params.pdf")
            plot_tuned_params(choice, statistic_names, path, f"{title}: IQN hyperparameters selected per training size")
            logger.info(f"Saved {path}")

    n_mc = int(mcq["n_toys"].min())
    present = set(summary["method"])
    headline = {m: ARM_STYLE[m] for m in ("IQN:baseline", "QR", "QR:cv") if m in present}
    iqn_arms = {m: ARM_STYLE[m] for m in ARM_STYLE if m.startswith("IQN:") and m in present}
    for lvl in alpha_levels:
        s = lvl["sigma"]
        for name, curves, what in (("iqn_vs_catboost", headline, "IQN vs. CatBoost"),
                                   ("iqn_arms", iqn_arms, "IQN ablation arms")):
            if not curves:
                continue
            path = os.path.join(out["plots_dir"], f"{name}_{s}sigma.pdf")
            qr_size_study.plot_error_vs_size(
                summary, statistic_names, s, path,
                f"{title}, {s}$\\sigma$ critical value: {what} vs. asymptotic, error against MC "
                f"({len(cells)} cells, {n_mc} toys each)", curves=curves)
            logger.info(f"Saved {path}")
        if len(table):
            path = os.path.join(out["plots_dir"], f"iqn_ablation_{s}sigma.pdf")
            plot_ablation(table, fit_log, s, path, f"{title}, {s}$\\sigma$: paired ablation against the tuned IQN")
            logger.info(f"Saved {path}")
    # Absolute MSE vs. size per statistic for one arm (iqn_size_study.mse_plot_method; 2026-10-27: holdout_es,
    # the best IQN arm overall in the first full run).
    mse_method = icfg.get("mse_plot_method", "IQN:holdout_es")
    if mse_method in present:
        for name in statistic_names:
            path = os.path.join(out["plots_dir"], f"mse_vs_size_{name}.pdf")
            plot_mse_vs_size(errors, name, mse_method, path,
                             f"{title}, {name}: {ARM_STYLE.get(mse_method, {}).get('label', mse_method)}, MSE against MC")
            logger.info(f"Saved {path}")
    logger.info(f"Saved {out['error_path']}")
