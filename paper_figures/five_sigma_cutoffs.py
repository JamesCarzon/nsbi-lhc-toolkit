"""Asymptotic cutoffs up to 5 sigma, with importance-sampled MC quantiles on top, for the Higgs (FAIR Universe) and
Gaussian-mixture examples (--experiment higgs | gmm).

Figure: one row per true nuisance value (EXPERIMENTS[...]["np_rows"]), one column per statistic (LRS, FTS narrow,
FTS wide). Each panel shows the 1-5 sigma cutoffs (two-sided Gaussian levels 2 Phi(k) - 1) against mu at that
nuisance value, with the other parameters nominal, in the statistic's colour with one line style per level: Wilks
for the LRS, the Asimov-width C_S for the FTS (nsbi_common_utils.asymptotics.fts_cutoffs_asimov), on the
QR-training scan grid and profile bounds that the MC stages also use. Importance-sampled quantiles are drawn at
every (mu*, nuisance) cell found in --mc_dir.

Stages:
  cutoffs     -- the asymptotic curves -> output/five_sigma_cutoffs[_gmm].npz
  mc          -- plain MC (Higgs only): --n_toys toys at one (--mu, --np) into <mc_dir>/mu{mu}_tes{np}/mc_<part>.csv
  is_mc       -- importance-sampled toys at every (--mu x --np) cell, one cell after the other, into
                 <mc_dir>/is_mu{mu}_{tes|nu}{np}/is_<part>.csv (--n_toys per cell; --seed, --part distinct per host)
  plot        -- the figure (all rows) and is_summary.csv in mc_dir
  plot_single -- the figure restricted to the first --np row
The mc / is_mc stages resume, and are run through run_five_sigma_mc.py so the workers keep their model cache.

Importance sampling (histogram model: a toy is independent Poisson counts per bin, so its probability is exact).
Toys come from a deterministic mixture of the model at theta_k = (mu + d_k s, nu_A(mu + d_k s)), with d_k in
IS_SHIFTS, s the Fisher standard error of mu at the true point and nu_A the Asimov restricted MLE of every other
parameter at that mu (the profile of the true point's Asimov data). Components with a non-positive expected yield
in any bin (far below mu = 0) are dropped. Toy i is drawn from component block[i mod len(block)], with two slots
per surviving component, and gets the balance-heuristic weight w = p(n | theta*) / sum_k pi_k p(n | theta_k), which
keeps E[w 1{T > c}] = P_theta*(T > c) exactly. The statistic is evaluated at the true mu as in the plain MC, and
tail probabilities and quantiles are the weighted empirical ones.
"""
import os

# Same CPU/threading setup as scripts/mc_point_vs_asymptotic.py. Must be set before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import glob
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "..", "examples")

import numpy as np
from scipy import stats

# np_name: the CSV column / directory prefix of the true nuisance value (physical units); np_param: how
# _np_to_param converts it to the fit parameter; bounds: where the profile bounds come from (see _setup).
EXPERIMENTS = {
    "higgs": {"dir": os.path.join(EXAMPLES, "FAIR_universe_Higgs_tautau"), "idx_np": "idx_tes", "np_name": "tes",
              "np_param": "identity", "np_rows": [-0.9, 0.0, 0.9], "np_label": r"\alpha_{\rm TES}^*",
              "np_display": lambda pull: round(1 + 0.002 * pull, 3),  # one TES pull = 0.2% energy scale
              "title": "Higgs measurement", "suffix": ""},
    "gmm": {"dir": os.path.join(EXAMPLES, "gaussian_mixture_spike_slab"), "idx_np": "idx_nu", "np_name": "nu",
            "np_param": "gmm_pull", "np_rows": [-0.5, 0.0, 0.5], "np_label": r"\nu",
            "title": "Gaussian mixture", "suffix": "_gmm"},
}
SIGMAS = [1, 2, 3, 4, 5]
ALPHAS = [float(2 * stats.norm.cdf(k) - 1) for k in SIGMAS]
MU_RANGE = (0.0, 3.0)
STATISTICS = {"LRS": "LRS", "FTS_narrow": "FTS_std0.5_df5", "FTS_wide": "FTS_std1.0_df5"}
TITLES = {"LRS": "LRS", "FTS_narrow": "FTS (Narrow)", "FTS_wide": "FTS (Wide)"}
# Solid at 1 sigma, sparser dashes with each level up to 5 sigma.
LEVEL_STYLES = ["-", (0, (8, 2)), (0, (5, 3)), (0, (2, 3)), (0, (1, 4))]
# IS mixture: shifts of mu in Fisher standard errors. The unshifted component keeps the weights bounded where the
# shifted ones put little mass.
IS_SHIFTS = [0.0, -6.0, -5.0, -4.0, -3.0, -2.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def _setup(exp):
    """chdir to the example, put its scripts on sys.path, and return (qr_train, ts, grid, statistics_cfg, bounds)."""
    cfg = EXPERIMENTS[exp]
    os.chdir(cfg["dir"])
    sys.path[:0] = [os.path.join(cfg["dir"], "scripts"), os.path.join(cfg["dir"], "scripts", "quantile_regression")]
    from toy_study import load_config, load_statistics_config
    full = load_config("config.pipeline.yaml")
    qr_train = full["train_quantile_regression"]
    ts = qr_train["test_statistics"]
    grid = np.linspace(ts["scan_range"][0], ts["scan_range"][1], ts["scan_size"])
    statistics_cfg = load_statistics_config(ts)
    statistics_cfg = {key: statistics_cfg[name] for key, name in STATISTICS.items()}
    if exp == "higgs":
        from toy_study import load_scan_bounds
        bounds = load_scan_bounds(full["construction_study"])
    else:
        from train_quantile_regression import SCAN_BOUNDS as bounds
    return qr_train, ts, grid, statistics_cfg, bounds


def _np_to_param(exp, value):
    if EXPERIMENTS[exp]["np_param"] == "gmm_pull":
        import gmm_analytic
        return gmm_analytic.pull_from_nu(value)
    return value


def _theta(exp, model, mu, np_value):
    theta = np.array(model["init_values"], dtype=float, copy=True)
    theta[model["idx_mu"]] = mu
    theta[model[EXPERIMENTS[exp]["idx_np"]]] = _np_to_param(exp, np_value)
    return theta


def cutoffs(exp, path):
    qr_train, ts, grid, statistics_cfg, bounds = _setup(exp)
    from nsbi_common_utils import asymptotics
    from train_quantile_regression import _build_statistics, build_model
    model = build_model(qr_train["histogram_fit_config"], qr_train["measurement"])
    rows = EXPERIMENTS[exp]["np_rows"]
    mu = grid[(grid >= MU_RANGE[0] - 1e-9) & (grid <= MU_RANGE[1] + 1e-9)]
    theta = np.array([_theta(exp, model, m, v) for v in rows for m in mu])
    cs = asymptotics.fts_cutoffs_asimov(model["model"], theta, grid, _build_statistics(statistics_cfg), ALPHAS,
                                        model["idx_mu"], bounds=bounds)
    out = {"mu": mu, "np": np.array(rows), "sigmas": np.array(SIGMAS)}
    for key in STATISTICS:
        out[key] = np.array([cs[a][key].reshape(len(rows), len(mu)) for a in ALPHAS])  # (sigma, np, mu)
    np.savez(path, **out)


def _check_on_grid(grid, mus):
    off = [m for m in mus if np.min(np.abs(grid - m)) > 1e-9]
    if off:
        raise ValueError(f"mu = {off} are not scan-grid points.")


def mc(exp, mc_dir, mu, np_value, n_toys, seed, part, n_jobs):
    if exp != "higgs":
        raise ValueError("The plain-MC stage is only wired for the Higgs example (qr_size_vs_asymptotic.run_mc).")
    qr_train, ts, grid, statistics_cfg, bounds = _setup(exp)
    import pandas as pd
    from qr_size_vs_asymptotic import CELL_COLS, run_mc
    from nsbi_common_utils.quantile_regression import _select_n_jobs
    _check_on_grid(grid, [mu])
    cell = pd.DataFrame([(mu, np_value)], columns=CELL_COLS)
    cfg = {"mc": {"n_toys": n_toys, "seed": seed},
           "output": {"mc_path": os.path.join(mc_dir, f"mu{mu:g}_tes{np_value:g}", f"mc_{part}.csv")}}
    run_mc(cfg, qr_train, ts["scan_parameter"], grid, statistics_cfg, cell, _select_n_jobs(n_jobs), bounds)


def is_cell_dir(exp, mc_dir, mu, np_value):
    return os.path.join(mc_dir, f"is_mu{mu:g}_{EXPERIMENTS[exp]['np_name']}{np_value:g}")


def _poisson_loglik(n, lam):
    """sum_b n_b log lam_b - lam_b (the n! term cancels in every weight); -inf if a bin with n_b > 0 has lam_b <= 0.
    lam: (..., B)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(n > 0, n * np.log(np.where(lam > 0, lam, np.nan)), 0.0) - lam
    return np.where(np.isnan(terms).any(axis=-1), -np.inf, terms.sum(axis=-1))


def is_proposal(exp, model, mu, np_value, scan_param, freeze_params, fit_strategy, bounds):
    """Mixture components of the IS run: {"theta": (K, P), "lam": (K, B), "lam_star": (B,), "log_pi": (K,),
    "block": list, "shifts": (K,), "s": float}, after dropping components with a non-positive expected yield."""
    from nsbi_common_utils import asymptotics
    theta_star = _theta(exp, model, mu, np_value)
    s = float(asymptotics.effective_information(asymptotics.expected_information(model["model"], theta_star),
                                                model["idx_mu"]) ** -0.5)
    lam_star = np.asarray(model["model"]._get_expected_hist(theta_star), dtype=float)
    model["model"].set_observed_data(expected_hist=lam_star)
    shifts = np.asarray(IS_SHIFTS)
    _, _, rmle = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=mu + shifts * s, fit_strategy=fit_strategy, freeze_params=freeze_params,
        statistics={"LRS": None}, return_rmle=True, bounds=bounds)
    theta = np.column_stack([rmle[name] for name in model["list_params"]])
    theta[0] = theta_star  # the unshifted component is the truth itself, not its Asimov refit
    lam = np.stack([np.asarray(model["model"]._get_expected_hist(t), dtype=float) for t in theta])
    keep = np.all(lam > 0, axis=1) & np.all(np.isfinite(lam), axis=1)
    if not keep[0]:
        raise ValueError(f"Non-positive expected yields at the true point mu = {mu}, {np_value}.")
    if not keep.all():
        print(f"IS proposal at mu = {mu:g}: dropped components with shifts {shifts[~keep].tolist()} "
              f"(non-positive expected yields)", flush=True)
    theta, lam, shifts = theta[keep], lam[keep], shifts[keep]
    block = [k for k in range(len(shifts)) for _ in range(2)]
    counts = np.bincount(block, minlength=len(shifts))
    return {"theta": theta, "lam": lam, "lam_star": lam_star, "log_pi": np.log(counts / counts.sum()),
            "block": block, "shifts": shifts, "s": s}


def _process_is_toy(sample_index, mu_true, np_value, np_col, rng_seed, lam, lam_star, log_pi, block,
                    fit_config_path, measurement, scan_param, scan_grid, fit_strategy, freeze_params,
                    statistics_cfg, results_path, fieldnames, bounds):
    """One IS toy (as train_quantile_regression._process_one_sample, with the toy drawn from mixture component
    block[sample_index % len(block)] and its log weight recorded)."""
    from scipy import special
    from train_quantile_regression import _get_cached_model, _build_statistics, append_result_row
    model = _get_cached_model(fit_config_path, measurement)
    comp = block[sample_index % len(block)]
    rng = np.random.default_rng(rng_seed)
    n = rng.poisson(lam[comp]).astype(float)
    log_w = float(_poisson_loglik(n, lam_star) - special.logsumexp(log_pi + _poisson_loglik(n, lam)))
    model["model"].set_observed_data(expected_hist=n.astype(np.asarray(model["model"].expected_hist).dtype))
    _, stat_values = model["inference"].perform_multi_profile_scan(
        parameter_name=scan_param, grid=scan_grid, fit_strategy=fit_strategy, freeze_params=freeze_params,
        statistics=_build_statistics(statistics_cfg), nullHypothesis=mu_true, bounds=bounds)
    row = {"sample_index": sample_index, "mu_true": mu_true, np_col: np_value, "component": comp,
           "log_w": log_w, **{f"{name}_value": v for name, v in stat_values.items()}}
    append_result_row(results_path, row, fieldnames)


def is_mc(exp, mc_dir, mus, np_values, n_toys, seed, part, n_jobs):
    """IS toys at every (mu, np) cell in turn: n_toys per cell, per-cell seeds SeedSequence([seed, cell, 11])."""
    qr_train, ts, grid, statistics_cfg, bounds = _setup(exp)
    import json
    from joblib import Parallel, delayed
    from train_quantile_regression import build_model, load_completed_samples
    from nsbi_common_utils.quantile_regression import _select_n_jobs
    _check_on_grid(grid, mus)
    fit_strategy, freeze_params = qr_train.get("fit_strategy", 2), qr_train.get("freeze_params", [])
    model = build_model(qr_train["histogram_fit_config"], qr_train["measurement"])
    np_col = f"{EXPERIMENTS[exp]['np_name']}_true"
    n_jobs = _select_n_jobs(n_jobs)
    cells = [(m, v) for v in np_values for m in mus]
    for c, (mu, np_value) in enumerate(cells):
        prop = is_proposal(exp, model, mu, np_value, ts["scan_parameter"], freeze_params, fit_strategy, bounds)
        out_dir = is_cell_dir(exp, mc_dir, mu, np_value)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"proposal_{part}.json"), "w") as f:
            json.dump({"params": list(model["list_params"]), **{k: np.asarray(v).tolist() for k, v in prop.items()}},
                      f, indent=1)
        results_path = os.path.join(out_dir, f"is_{part}.csv")
        seeds = np.random.SeedSequence([seed, c, 11]).spawn(n_toys)
        done = load_completed_samples(results_path)
        fieldnames = ["sample_index", "mu_true", np_col, "component", "log_w"] + [f"{k}_value" for k in statistics_cfg]
        todo = [i for i in range(n_toys) if i not in done]
        print(f"IS cell mu = {mu:g}, {np_col} = {np_value:g}: s = {prop['s']:.4f}, mu_k = "
              f"{np.round(prop['theta'][:, model['idx_mu']], 3).tolist()}; {len(todo)} of {n_toys} toys to throw",
              flush=True)
        if todo:
            Parallel(n_jobs=n_jobs, backend="loky", verbose=2)(
                delayed(_process_is_toy)(
                    i, mu, np_value, np_col, seeds[i], prop["lam"], prop["lam_star"], prop["log_pi"], prop["block"],
                    qr_train["histogram_fit_config"], qr_train["measurement"], ts["scan_parameter"], grid,
                    fit_strategy, freeze_params, statistics_cfg, results_path, fieldnames, bounds)
                for i in todo)


def load_is(exp, mc_dir):
    """{(mu, np): DataFrame of IS toys (statistic values, component, log_w)} over every part."""
    import pandas as pd
    np_name = EXPERIMENTS[exp]["np_name"]
    out = {}
    for d in sorted(glob.glob(os.path.join(mc_dir, f"is_mu*_{np_name}*"))):
        parts = [pd.read_csv(p).assign(part=os.path.basename(p)) for p in sorted(glob.glob(os.path.join(d, "is_*.csv")))]
        parts = [p for p in parts if len(p)]
        if parts:
            df = pd.concat(parts, ignore_index=True).drop_duplicates(["part", "sample_index"])
            out[(float(df.mu_true.iloc[0]), float(df[f"{np_name}_true"].iloc[0]))] = df
    return out


def weighted_upper_quantile(x, w, alpha):
    """c with (1/N) sum_i w_i 1{x_i > c} = 1 - alpha (the IS estimate of P(T > c), unbiased with E[w] = 1)."""
    order = np.argsort(x)[::-1]
    tail = np.cumsum(w[order]) / len(x)
    j = np.searchsorted(tail, 1 - alpha)
    return float(x[order][min(j, len(x) - 1)])


def is_quantiles(df, key, n_boot=200, seed=0):
    """{alpha: (quantile, lo, hi, ess_tail)}: weighted quantile, 95% bootstrap interval over toys, and the effective
    sample size (sum w)^2 / sum w^2 of the toys beyond the quantile."""
    x = df[f"{key}_value"].to_numpy()
    w = np.exp(df["log_w"].to_numpy())
    ok = np.isfinite(x)
    x, w = x[ok], w[ok]
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, len(x), len(x)) for _ in range(n_boot)]
    out = {}
    for a in ALPHAS:
        q = weighted_upper_quantile(x, w, a)
        bq = [weighted_upper_quantile(x[b], w[b], a) for b in boots]
        wt = w[x > q]
        out[a] = (q, *np.quantile(bq, [0.025, 0.975]), float(wt.sum() ** 2 / max((wt ** 2).sum(), 1e-300)))
    return out


def load_mc(exp, mc_dir):
    """{(mu, np): DataFrame of plain-MC statistic values} over every part (duplicate toys dropped)."""
    import pandas as pd
    np_name = EXPERIMENTS[exp]["np_name"]
    out = {}
    for d in sorted(glob.glob(os.path.join(mc_dir, f"mu*_{np_name}*"))):
        parts = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(d, "mc_*.csv")))]
        parts = [p for p in parts if len(p)]
        if parts:
            df = pd.concat(parts, ignore_index=True).drop_duplicates()
            out[(float(df.mu_true.iloc[0]), float(df[f"{np_name}_true"].iloc[0]))] = df
    return out


def write_is_summary(exp, d, mc_data, is_data, is_q, path):
    """Per (cell, statistic, sigma): asymptotic cutoff, IS quantile with its interval, tail ESS and mean weight
    (should be ~1), and the plain-MC quantile where plain MC exists and it is estimable."""
    import pandas as pd
    np_name = EXPERIMENTS[exp]["np_name"]
    rows = []
    for (mu_t, np_t), df in sorted(is_data.items()):
        i_np = int(np.argmin(np.abs(d["np"] - np_t)))
        i_mu = int(np.argmin(np.abs(d["mu"] - mu_t)))
        on_curve = abs(d["np"][i_np] - np_t) < 1e-9 and abs(d["mu"][i_mu] - mu_t) < 1e-9
        mean_w = float(np.exp(df["log_w"]).mean())
        for key in STATISTICS:
            x_mc = mc_data[(mu_t, np_t)][f"{key}_value"].to_numpy() if (mu_t, np_t) in mc_data else None
            for k, a in enumerate(ALPHAS):
                q, lo, hi, ess = is_q[(mu_t, np_t)][key][a]
                row = {"mu": mu_t, np_name: np_t, "statistic": key, "sigma": SIGMAS[k],
                       "asymptotic": float(d[key][k, i_np, i_mu]) if on_curve else np.nan,
                       "is_quantile": q, "is_lo": lo, "is_hi": hi, "is_tail_ess": ess, "is_n": len(df),
                       "is_mean_w": mean_w}
                if x_mc is not None and len(x_mc) * (1 - a) >= 10:
                    n = len(x_mc)
                    row.update(mc_quantile=float(np.quantile(x_mc, a)), mc_n=n,
                               **dict(zip(["mc_lo", "mc_hi"],
                                          np.quantile(x_mc, stats.beta.ppf([0.025, 0.975], n * a, n * (1 - a) + 1)))))
                rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path}")


def plot(exp, path, mc_dir, out_dir, np_rows=None):
    """Rows: nuisance values (np_rows, default every row of the npz); columns: statistics. Cutoffs in the
    statistic's colour with one line style per level, IS quantiles (95% bootstrap intervals) at every IS cell."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import paper_style

    cfg = EXPERIMENTS[exp]
    paper_style.apply()
    d = np.load(path)
    mu = d["mu"]
    rows = list(d["np"]) if np_rows is None else np_rows
    is_data = load_is(exp, mc_dir)
    is_q = {cell: {key: is_quantiles(df, key) for key in STATISTICS} for cell, df in is_data.items()}
    if np_rows is None and is_data:
        write_is_summary(exp, d, load_mc(exp, mc_dir), is_data, is_q, os.path.join(mc_dir, "is_summary.csv"))

    fig, axes = plt.subplots(len(rows), 3, figsize=(16, 1.0 + 4.6 * len(rows)), sharex=True, squeeze=False)
    for i, np_value in enumerate(rows):
        i_np = int(np.argmin(np.abs(d["np"] - np_value)))
        for j, key in enumerate(STATISTICS):
            ax = axes[i, j]
            color = paper_style.LRS_COLOR if key == "LRS" else paper_style.FTS_COLOR
            for k, s in enumerate(SIGMAS):
                ax.plot(mu, d[key][k, i_np], color=color, ls=LEVEL_STYLES[k], lw=3)
                ax.text(MU_RANGE[1] + 0.14, d[key][k, i_np][-1], rf"${s}\sigma$", va="center", ha="left", fontsize=14)
            for (mu_t, np_t), qs in is_q.items():
                if abs(np_t - np_value) > 1e-9:
                    continue
                for q, lo, hi, _ in qs[key].values():
                    ax.errorbar(mu_t, q, yerr=[[q - lo], [hi - q]], fmt="+", ms=13, mec="black",
                                mew=2.5, ecolor="black", capsize=3, zorder=6)
            ax.set_xlim(MU_RANGE[0] - 0.1, MU_RANGE[1] + 0.1)  # padded so the end points' markers are not clipped
            if i == 0:
                ax.set_title(TITLES[key])
            if i == len(rows) - 1:
                ax.set_xlabel(r"$\mu$")
            if j == 0:
                ax.set_ylabel(rf"${cfg['np_label']} = {cfg.get('np_display', lambda v: v)(np_value):g}$" + "\n" + "Cutoff" if len(rows) > 1 else "Cutoff")
    shown = [len(df) for (_, np_t), df in is_data.items() if any(abs(np_t - r) < 1e-9 for r in rows)]
    handles = [Line2D([], [], color="black", ls=LEVEL_STYLES[k], lw=2.5) for k in range(len(SIGMAS))]
    labels = [rf"${s}\sigma$" for s in SIGMAS]
    if shown:
        handles.append(Line2D([], [], marker="+", ls="", mec="black", mew=2.5, ms=14))
        labels.append("Importance sampling")
        print(f"IS cells drawn: {len(shown)}, toys per cell {min(shown)}-{max(shown)}")
    paper_style.frame_figure(fig)
    paper_style.bottom_legend(fig, handles, labels, ncol=len(labels), fontsize=18, y=0.2 / fig.get_figheight())
    fig.tight_layout(rect=(0.01, 1.0 / fig.get_figheight(), 0.98, 1 - 0.15 / fig.get_figheight()), w_pad=2.5)
    stem = f"five_sigma_cutoffs_{'higgs' if exp == 'higgs' else 'gmm'}"
    if np_rows is not None:
        stem += f"_{cfg['np_name']}{rows[0]:g}"
    paper_style.save(fig, os.path.join(out_dir, stem))
    print(f"saved {stem}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", choices=list(EXPERIMENTS), default="higgs")
    parser.add_argument("--stage", choices=["cutoffs", "mc", "is_mc", "plot", "plot_single"], required=True)
    parser.add_argument("--out_dir", default=os.path.join(HERE, "output"))
    parser.add_argument("--mc_dir", default=None, help="Default: <example>/output/five_sigma_study.")
    parser.add_argument("--mu", type=float, nargs="+", default=[1.0])
    parser.add_argument("--np", "--tes", dest="np_values", type=float, nargs="+", default=[0.0],
                        help="True nuisance value(s), physical units (Higgs TES, GMM nu).")
    parser.add_argument("--n_toys", type=int, default=None, help="mc: toys; is_mc: toys per cell.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--part", type=str, default=None)
    parser.add_argument("--n_jobs", type=int, default=-2)
    args = parser.parse_args()
    exp = args.experiment
    out_dir = os.path.abspath(args.out_dir)
    mc_dir = os.path.abspath(args.mc_dir or os.path.join(EXPERIMENTS[exp]["dir"], "output", "five_sigma_study"))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"five_sigma_cutoffs{EXPERIMENTS[exp]['suffix']}.npz")
    if args.stage == "cutoffs":
        cutoffs(exp, path)
    elif args.stage in ("mc", "is_mc"):
        if args.n_toys is None or args.seed is None or not args.part:
            raise ValueError(f"--stage {args.stage} needs --n_toys, --seed and --part.")
        if args.stage == "mc":
            mc(exp, mc_dir, args.mu[0], args.np_values[0], args.n_toys, args.seed, args.part, args.n_jobs)
        else:
            is_mc(exp, mc_dir, args.mu, args.np_values, args.n_toys, args.seed, args.part, args.n_jobs)
    else:
        plot(exp, path, mc_dir, out_dir, args.np_values[:1] if args.stage == "plot_single" else None)


if __name__ == "__main__":
    main()
