# ARCHIVED (superseded by ../sample_size_scaling.py, the MC/QR/formula cutoff comparison). Kept for
# reference only: its sys.path setup assumes it lives in scripts/asymptotic/, and its config block
# (sample_size_scaling_study: rates, n_mc, single focus) no longer exists. Outputs are in
# output/archive/sample_size_scaling_study_archive_pre_cutoff_comparison/.
"""Asymptotic cutoffs vs. sample size for the histogram model: LRS vs. Wilks and FTS vs. the
plug-in formula (Prop. 3, eq. 9), each against a high-budget Monte Carlo cutoff.

Model: the binned (HistFactory-style) model of `config_fit_histogram.yml`, theta = (mu, alpha) with
alpha = nu_pull = pull_from_nu(nu). Expected counts in SR bin b, for sample size n (total Poisson
rate; the workspace templates are normalised to NOMINAL_RATE = 1050, i.e. 50 pos + 1000 neg at mu=1
before the SR filter):

    lambda_b(theta; k) = k [ mu Y_pos,b V_pos,b(alpha) + Y_neg,b V_neg,b(alpha) ],   k = n / 1050,

with V the strategy-5 interpolation of the Up/Dn ratio templates, and

    NLL = -2 log L = -2 sum_b [ n_b log lambda_b - lambda_b ] + alpha^2.

Sample size is changed by scaling every binned sample's nominal yields in the workspace by k (the
Up/Dn ratios are untouched); the alpha^2 auxiliary constraint does not scale.

Per toy (thrown from the scaled model at the true (mu0, nu)), one Minuit profile scan over the mu
grid gives both statistics at mu0 (`inference.perform_multi_profile_scan`):
  - LRS(mu0) = NLL_p(mu0) - min_grid NLL_p;
  - FTS(mu0) = NLL_p(mu0) + 2 log sum_i w_i exp(-NLL_p(mu_i) / 2), w_i the focus pdf on the grid,
    renormalised (Riemann sum, `inference._to_test_statistic`);
  - alpha_hat(mu0), the restricted MLE of alpha.

Cutoffs at level ALPHA (1 sigma):
  - Q_MC: empirical ALPHA-quantile of the statistic over the cell's toys (bootstrap SE -> noise floor);
  - Wilks (LRS): chi2_1 ALPHA-quantile;
  - eq. (9) (FTS), q = 1: per toy C = chi2_1 quantile + log 2 pi - log J_e(mu0, alpha_hat; k)
    + 2 log f(mu0); Q_eq9 is the mean of C over the cell's toys. J is the exact expected Fisher
    information of the binned model,

        J(theta; k) = sum_b grad lambda_b grad lambda_b^T / lambda_b + diag(0, 1),

    (the diag(0, 1) is the information of the alpha^2 constraint: log L contains -alpha^2 / 2),
    with grad lambda_b by forward-mode autodiff through the interpolation, and
    J_e = J_mumu - J_mualpha^2 / J_alphaalpha the effective information for mu (Schur complement).

Rates are processed largest first. After each rate the raw per-toy arrays are merged into
`results_path` and the 2x2 figure is redrawn from all completed rates. A rerun skips rates that
already have n_mc toys and tops up rates that have fewer: toy t of a cell always gets the same seed
(`toy_seeds`), so e.g. a 200-toy pass followed by a 1000-toy rerun is identical to a single 1000-toy
run. Rates not yet topped up are NaN-padded in the file (`n_done` records each rate's toy count).
The figure: top LRS vs. Wilks, bottom FTS vs. eq. (9); relative MSE
mean_{mu0,nu}(Q_formula - Q_MC)^2 / mean_{mu0,nu} Q_MC^2 vs. n, with the range this estimate would
have from MC noise alone if the formula were exact (`noise_band`; its mean is the noise floor
mean SE^2 / mean Q_MC^2, so an exact formula scatters around it).

A second figure, `<plot name>_quantiles.pdf`, shows the cutoffs themselves: one row per n (ascending),
columns LRS and FTS on a shared y-axis per row, with the MC quantile vs. mu0 (thin grey, band +-1
bootstrap SE) and the asymptotic formula (thick blue: Wilks for LRS, eq. (9) for FTS), one line per true nu.
"""

import os

# Histogram-only script -- force CPU and single-threaded math per joblib worker (same reasoning as
# train_quantile_regression.py). Must be set before `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import logging
import warnings

import numpy as np
import yaml
import jax
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from joblib import Parallel, delayed
from scipy import stats

import nsbi_common_utils
from nsbi_common_utils import asymptotics
from nsbi_common_utils.trunct import trunct
from nsbi_common_utils.quantile_regression import _select_n_jobs
import sys
# Shared modules (toy_study, ...) live one level up, in scripts/; the QR modules this study reuses
# (train_quantile_regression, perform_construction_study) in scripts/quantile_regression/.
_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from nsbi_common_utils.workspace_builder import scale_workspace
from train_quantile_regression import SCAN_BOUNDS, _cap_n_jobs_by_memory

import gmm_analytic

jax.config.update("jax_enable_x64", True)

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

LRS_COLOR = "black"
FTS_COLOR = "blue"
RAW_KEYS = ("lrs", "fts", "c_eq9", "alpha_hat")


def parse_args():
    parser = argparse.ArgumentParser(
        description="LRS vs. Wilks and FTS vs. eq. (9) cutoffs against Monte Carlo, vs. sample size, "
                    "for the histogram model."
    )
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--n_mc", type=int, default=None, help="Override the config's n_mc.")
    parser.add_argument("--n_jobs", type=int, default=None, help="Override the config's n_jobs.")
    parser.add_argument("--mem_per_worker_gb", type=float, default=2.0,
                        help="Memory assumed per joblib worker when capping n_jobs by available RAM "
                             "(measured ~0.5 GB for this script's workers; default 2.0 is conservative).")
    parser.add_argument("--plot_only", action="store_true",
                        help="Redraw the figure from the saved results without throwing toys.")
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _atomic_savefig(path, **kwargs):
    kwargs.setdefault("format", os.path.splitext(path)[1].lstrip("."))
    tmp_path = f"{path}.tmp{os.getpid()}"
    plt.savefig(tmp_path, **kwargs)
    os.replace(tmp_path, path)


def _atomic_savez(path, **arrays):
    tmp_path = f"{path}.tmp{os.getpid()}.npz"
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, path)


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def build_scaled_model(base_workspace, measurement, k):
    """sbi_parametric_model + inference wrapper for the workspace scaled by k. Mirrors
    train_quantile_regression.build_model."""
    model = nsbi_common_utils.models.sbi_parametric_model(
        workspace=scale_workspace(base_workspace, k), measurement_to_fit=measurement)
    list_params, init_values = model.get_model_parameters()
    if model.num_unconstrained_param != 1 or list_params != ["mu", "nu_pull"]:
        raise ValueError(f"Expected parameters ['mu', 'nu_pull'] with mu unconstrained, got {list_params}")
    inference_obj = nsbi_common_utils.inference.inference(
        model_nll=model.model,
        initial_values=init_values,
        list_parameters=list_params,
        num_unconstrained_params=model.num_unconstrained_param,
        model_grad=model.model_grad,
    )
    return {
        "model": model,
        "inference": inference_obj,
        "init_values": init_values,
        "idx_mu": list_params.index("mu"),
        "idx_nu": list_params.index("nu_pull"),
    }


def effective_info_log(m, mu0, alpha):
    """log J_e(mu0, alpha) of the binned model: J = sum_b grad lambda_b grad lambda_b^T / lambda_b
    + diag(0, 1) (the alpha^2 constraint), J_e = J_mumu - J_mualpha^2 / J_alphaalpha."""
    theta = np.empty(2)
    theta[m["idx_mu"]], theta[m["idx_nu"]] = mu0, alpha
    J = asymptotics.expected_information(m["model"], theta)
    return np.log(asymptotics.effective_information(J, m["idx_mu"]))


# Per-process caches: the base workspace (ROOT I/O, built once) and the model for the current k.
_base_workspace = {}
_scaled_model = {}


def _get_model(fit_config_path, measurement, k):
    if fit_config_path not in _base_workspace:
        _base_workspace[fit_config_path] = nsbi_common_utils.workspace_builder.WorkspaceBuilder(
            config_path=fit_config_path).build()
    key = (fit_config_path, measurement, k)
    if key not in _scaled_model:
        _scaled_model.clear()
        _scaled_model[key] = build_scaled_model(_base_workspace[fit_config_path], measurement, k)
    return _scaled_model[key]


def toy_seeds(seed, rate_index, cell_index, n_rates, n_cells, n_mc):
    """Seeds of toys 0..n_mc-1 of one cell, independent of processing order and of how toys are
    split into tasks. SeedSequence.spawn gives child t the same seed whatever the number of children,
    so the seeds for a smaller n_mc are a prefix of those for a larger one."""
    rate_ss = np.random.SeedSequence(seed).spawn(n_rates)[rate_index]
    return rate_ss.spawn(n_cells)[cell_index].spawn(n_mc)


def run_toys(k, mu0, nu, seeds, cfg):
    """Throw one toy per seed at (mu0, nu) and return per-toy LRS, FTS, eq. (9) C and alpha_hat."""
    m = _get_model(cfg["histogram_fit_config"], cfg["measurement"], k)
    ts = cfg["test_statistics"]
    scan_grid = np.linspace(*ts["scan_range"], ts["scan_size"])
    focus = trunct(**ts["focus"])
    statistics = {"LRS": None, "FTS": focus}
    const = stats.chi2.ppf(cfg["alpha"], 1) + np.log(2 * np.pi) + 2 * focus.logpdf(mu0)

    true_param_vec = np.array(m["init_values"], dtype=float, copy=True)
    true_param_vec[m["idx_mu"]] = mu0
    true_param_vec[m["idx_nu"]] = gmm_analytic.pull_from_nu(nu)

    out = {key: np.empty(len(seeds)) for key in RAW_KEYS}
    for t, s in enumerate(seeds):
        toy = m["model"].throw_toy(true_param_vec, np.random.default_rng(s))
        m["model"].set_observed_data(**toy)
        _, stat_values, rmle = m["inference"].perform_multi_profile_scan(
            parameter_name=ts["scan_parameter"], grid=scan_grid, fit_strategy=cfg["fit_strategy"],
            freeze_params=cfg["freeze_params"], statistics=statistics, nullHypothesis=mu0,
            return_rmle=True, bounds=SCAN_BOUNDS)
        alpha_hat = float(rmle["nu_pull"])
        out["lrs"][t] = stat_values["LRS"]
        out["fts"][t] = stat_values["FTS"]
        out["alpha_hat"][t] = alpha_hat
        out["c_eq9"][t] = const - effective_info_log(m, mu0, alpha_hat)
    return out


def run_rate(rate_index, cfg, mu_grid, nu_grid, first, stop, n_jobs, toys_per_task):
    """Toys first..stop-1 of every (mu0, nu) cell for one rate. Returns raw arrays (M, V, stop - first)."""
    rate = cfg["rates"][rate_index]
    k = rate / cfg["nominal_rate"]
    M, V = len(mu_grid), len(nu_grid)
    tasks = []
    for m_i in range(M):
        for v_i in range(V):
            seeds = toy_seeds(cfg["seed"], rate_index, m_i * V + v_i, len(cfg["rates"]), M * V, stop)
            for start in range(first, stop, toys_per_task):
                tasks.append((m_i, v_i, start - first, seeds[start:min(start + toys_per_task, stop)]))

    outs = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_toys)(k, mu_grid[m_i], nu_grid[v_i], seeds, cfg) for m_i, v_i, _, seeds in tasks
    )
    raw = {key: np.empty((M, V, stop - first)) for key in RAW_KEYS}
    for (m_i, v_i, start, seeds), out in zip(tasks, outs):
        for key in RAW_KEYS:
            raw[key][m_i, v_i, start:start + len(seeds)] = out[key]
    return raw


def summarize(raw, rates, alpha, n_boot, seed):
    """Per (rate, mu0, nu) cutoffs from raw per-toy arrays (R, M, V, n_mc), R aligned with `rates`.
    Non-finite toys are dropped. The bootstrap is seeded per (rate, mu0, nu) cell, so a cell's noise
    floor does not change as more rates are added."""
    shape = raw["lrs"].shape[:-1]
    s = {name: np.empty(shape) for name in ("q_lrs", "se_lrs", "q_fts", "se_fts", "q_eq9")}
    for idx in np.ndindex(shape):
        rng = np.random.default_rng([seed, int(rates[idx[0]]), idx[1], idx[2]])
        for stat in ("lrs", "fts"):
            x = raw[stat][idx]
            x = x[np.isfinite(x)]
            s[f"q_{stat}"][idx] = np.quantile(x, alpha)
            boot = x[rng.integers(0, len(x), size=(n_boot, len(x)))]
            s[f"se_{stat}"][idx] = np.quantile(boot, alpha, axis=1).std()
        c = raw["c_eq9"][idx]
        s["q_eq9"][idx] = c[np.isfinite(c)].mean()
    s["q_wilks"] = np.full(shape, stats.chi2.ppf(alpha, 1))
    return s


def rel_mse(q_formula, q_mc, se_mc):
    """Relative MSE and MC noise floor over the (mu0, nu) axes, per rate."""
    denom = np.mean(q_mc ** 2, axis=(1, 2))
    return (np.mean((q_formula - q_mc) ** 2, axis=(1, 2)) / denom,
            np.mean(se_mc ** 2, axis=(1, 2)) / denom)


def noise_band(q_mc, se_mc, level=0.95, n_draws=20000, seed=0):
    """Central `level` interval of the RelMSE estimate if the formula were exact, per rate. Then each
    cell's (Q_formula - Q_MC)^2 = SE^2 X with X ~ chi2_1 independently across cells, so the RelMSE is
    sum_c SE_c^2 X_c / (K mean Q_MC^2), whose quantiles are computed here by direct simulation."""
    rng = np.random.default_rng(seed)
    se2 = (se_mc ** 2).reshape(len(se_mc), -1)                  # (R, K)
    x = rng.chisquare(1, size=(n_draws, se2.shape[1]))          # (draws, K)
    null = (x @ se2.T) / se2.shape[1] / np.mean(q_mc ** 2, axis=(1, 2))  # (draws, R)
    return np.quantile(null, [(1 - level) / 2, (1 + level) / 2], axis=0)


def make_figure(rates, mu_grid, nu_grid, summary, cfg, path):
    """rates ascending, summary arrays (R, M, V) aligned with them. Drawn in matplotlib's default
    style (importing train_quantile_regression switches the global style to mplhep's ATLAS)."""
    with plt.style.context("default"):
        _make_figure(rates, mu_grid, nu_grid, summary, cfg, path)


def _make_figure(rates, mu_grid, nu_grid, summary, cfg, path):
    rates = np.asarray(rates, float)
    focus = cfg["test_statistics"]["focus"]
    rows = (
        ("LRS", LRS_COLOR, "q_wilks", "q_lrs", "se_lrs", "Wilks"),
        ("FTS", FTS_COLOR, "q_eq9", "q_fts", "se_fts", "eq. (9)"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(6, 7.5), squeeze=False)

    for r, (stat, color, qf, qm, se, formula) in enumerate(rows):
        ax = axes[r, 0]
        _style_axis(ax)
        rel, floor = rel_mse(summary[qf], summary[qm], summary[se])
        ax.plot(rates, rel, color=color, marker="o", markersize=3, linewidth=1.5, label=f"{formula} vs. MC")
        lo, hi = noise_band(summary[qm], summary[se])
        ax.fill_between(rates, lo, hi, color="grey", alpha=0.2, linewidth=0,
                        label="95% range if formula exact (MC noise only)")
        ax.plot(rates, floor, color="grey", linestyle="--", linewidth=1.2, label="its mean (MC noise floor)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(rates, [f"{r:g}" for r in rates])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel(r"sample size $n$ (Poisson rate)")
        ax.set_ylabel("relative MSE")
        ax.set_title(rf"{stat}: {formula} vs. MC cutoff, full $(\mu_0, \nu)$ grid", fontsize=10)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    fig.suptitle(
        rf"1$\sigma$ cutoffs vs. sample size (histogram model)" "\n"
        rf"FTS focus: t, loc={focus['mu']}, scale={focus['sigma']}, df={focus['df']}, on [{focus['a']:g}, {focus['b']:g}]",
        fontsize=10)
    _atomic_savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


MC_LINE_COLOR = "#52514e"
FORMULA_COLOR = "#2a78d6"


def make_quantile_figure(rates, n_done, mu_grid, nu_grid, summary, cfg, path):
    """One row per sample size n (ascending), columns LRS and FTS: MC 1-sigma cutoff vs. mu0 (thin grey,
    band = +-1 bootstrap SE) and the asymptotic formula (thick blue; Wilks for LRS, eq. (9) for FTS),
    one line per true nu."""
    with plt.style.context("default"):
        _make_quantile_figure(rates, n_done, mu_grid, nu_grid, summary, cfg, path)


def _make_quantile_figure(rates, n_done, mu_grid, nu_grid, summary, cfg, path):
    cols = (("LRS", "q_lrs", "se_lrs", "q_wilks", "Wilks"), ("FTS", "q_fts", "se_fts", "q_eq9", "eq. (9)"))
    R = len(rates)
    fig, axes = plt.subplots(R, 2, figsize=(10, 2.1 * R + 1.2), sharex=True, sharey="row", squeeze=False)
    for r, rate in enumerate(rates):
        for c, (stat, qm, se, qf, formula) in enumerate(cols):
            ax = axes[r, c]
            _style_axis(ax)
            for v_i in range(len(nu_grid)):
                q, e = summary[qm][r, :, v_i], summary[se][r, :, v_i]
                ax.fill_between(mu_grid, q - e, q + e, color=MC_LINE_COLOR, alpha=0.08, linewidth=0)
                ax.plot(mu_grid, q, color=MC_LINE_COLOR, linewidth=1.0)
                if stat == "FTS":
                    ax.plot(mu_grid, summary[qf][r, :, v_i], color=FORMULA_COLOR, linewidth=1.2)
            if stat == "LRS":  # Wilks does not depend on (mu0, nu): one line
                ax.axhline(summary[qf][r, 0, 0], color=FORMULA_COLOR, linewidth=1.2)
            ax.grid(axis="y", color="0.9", linewidth=0.6)
            ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_title(f"{stat}: MC vs. {formula}", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"$n={rate:g}$\n({int(n_done[r])} toys/cell)\n1$\\sigma$ cutoff", fontsize=9)
            if r == R - 1:
                ax.set_xlabel(r"true $\mu$")

    handles = [plt.Line2D([], [], color=MC_LINE_COLOR, linewidth=1.0,
                          label=r"MC quantile, one line per true $\nu$ (band: $\pm1$ bootstrap SE)"),
               plt.Line2D([], [], color=FORMULA_COLOR, linewidth=1.2,
                          label=r"asymptotic formula (Wilks / eq. (9)), one line per true $\nu$")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    _atomic_savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def load_results(path):
    if not os.path.exists(path):
        return None
    with np.load(path) as f:
        return {key: f[key] for key in f.files}


def check_compatible(saved, mu_grid, nu_grid, cfg):
    """A resumed run must use the same grids, seed and statistic definitions (n_mc may differ)."""
    ts = cfg["test_statistics"]
    expected = dict(mu_grid=mu_grid, nu_grid=nu_grid, seed=cfg["seed"], alpha=cfg["alpha"],
                    scan_range=ts["scan_range"], scan_size=ts["scan_size"],
                    focus=[ts["focus"][k] for k in ("a", "b", "df", "mu", "sigma")])
    for key, value in expected.items():
        if not np.array_equal(saved[key], np.asarray(value)):
            raise ValueError(f"Saved results have {key}={saved[key]}, config gives {value}; "
                             f"move the results file aside to start over.")


def check_rate_indices(saved, cfg):
    """Toy seeds are indexed by a rate's position in cfg["rates"] (`toy_seeds`), so every saved rate must
    keep its position: new rates may only be appended. Files written before `rate_index` was recorded
    get it filled in from the current config."""
    positions = []
    for rate in saved["rates"]:
        if rate not in cfg["rates"]:
            raise ValueError(f"Saved rate {rate:g} is not in the config's rates {cfg['rates']}")
        positions.append(cfg["rates"].index(rate))
    positions = np.asarray(positions, int)
    if "rate_index" not in saved:
        saved["rate_index"] = positions
    elif not np.array_equal(saved["rate_index"], positions):
        raise ValueError(f"Saved rates {saved['rates']} were thrown at list positions {saved['rate_index']}, "
                         f"but the config puts them at {positions}; only append new rates to `rates`.")


def redraw(saved, cfg, mu_grid, nu_grid, plot_path):
    order = np.argsort(saved["rates"])
    raw = {key: saved[key][order] for key in RAW_KEYS}
    summary = summarize(raw, saved["rates"][order], cfg["alpha"], cfg["n_boot"], cfg["seed"])
    make_figure(saved["rates"][order], mu_grid, nu_grid, summary, cfg, plot_path)
    logger.info(f"Saved {plot_path}")
    quantile_path = plot_path.replace(".pdf", "_quantiles.pdf")
    make_quantile_figure(saved["rates"][order], saved["n_done"][order], mu_grid, nu_grid, summary, cfg, quantile_path)
    logger.info(f"Saved {quantile_path}")
    for rate, *vals in zip(saved["rates"][order],
                           *rel_mse(summary["q_wilks"], summary["q_lrs"], summary["se_lrs"]),
                           *rel_mse(summary["q_eq9"], summary["q_fts"], summary["se_fts"])):
        logger.info(f"  n={rate:g}: RelMSE Wilks={vals[0]:.3e} (floor {vals[1]:.3e}), "
                    f"eq9={vals[2]:.3e} (floor {vals[3]:.3e})")


def main():
    args = parse_args()
    cfg = load_config(args.config)["sample_size_scaling_study"]
    n_mc = args.n_mc if args.n_mc is not None else cfg["n_mc"]
    n_jobs = _cap_n_jobs_by_memory(_select_n_jobs(args.n_jobs if args.n_jobs is not None else cfg["n_jobs"]),
                                   mem_per_worker_bytes=args.mem_per_worker_gb * 1024 ** 3)
    mu_grid = np.asarray(cfg["grid"]["mu"], float)
    nu_grid = np.asarray(cfg["grid"]["nu"], float)
    ts = cfg["test_statistics"]
    scan_grid = np.linspace(*ts["scan_range"], ts["scan_size"])

    # nullHypothesis snaps to the nearest scan point, so every true mu must be one exactly.
    off_grid = [mu for mu in mu_grid if np.min(np.abs(scan_grid - mu)) > 1e-9]
    if off_grid:
        raise ValueError(f"True mu values {off_grid} are not on the scan grid "
                         f"linspace({ts['scan_range']}, {ts['scan_size']})")

    results_path = cfg["output"]["results_path"]
    plot_path = os.path.join(cfg["output"]["plots_dir"], "sample_size_scaling.pdf")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    os.makedirs(cfg["output"]["plots_dir"], exist_ok=True)

    saved = load_results(results_path)
    if saved is not None:
        check_compatible(saved, mu_grid, nu_grid, cfg)
        check_rate_indices(saved, cfg)
    if args.plot_only:
        if saved is None:
            raise FileNotFoundError(results_path)
        redraw(saved, cfg, mu_grid, nu_grid, plot_path)
        return

    for rate_index in sorted(range(len(cfg["rates"])), key=lambda i: -cfg["rates"][i]):
        rate = cfg["rates"][rate_index]
        row = None if saved is None else np.flatnonzero(saved["rates"] == rate)
        row = int(row[0]) if row is not None and row.size else None
        n_have = 0 if row is None else int(saved["n_done"][row])
        if n_have >= n_mc:
            logger.info(f"n={rate}: {n_have} toys per cell already in {results_path}, skipping")
            continue

        k = rate / cfg["nominal_rate"]
        m = _get_model(cfg["histogram_fit_config"], cfg["measurement"], k)
        log_je = effective_info_log(m, 1.0, 0.0)
        logger.info(f"n={rate} (k={k:g}): J_e(mu=1, nu=0) = {np.exp(log_je):.4g}, J_e / k = {np.exp(log_je) / k:.4g}; "
                    f"throwing toys {n_have}..{n_mc - 1} per cell")

        raw = run_rate(rate_index, cfg, mu_grid, nu_grid, n_have, n_mc, n_jobs, cfg["toys_per_task"])
        n_bad = {key: int((~np.isfinite(raw[key])).sum()) for key in RAW_KEYS}
        if any(n_bad.values()):
            logger.warning(f"n={rate}: non-finite per-toy values {n_bad} (dropped from quantiles)")

        if saved is None:
            ts_focus = [ts["focus"][key] for key in ("a", "b", "df", "mu", "sigma")]
            saved = dict(rates=np.empty(0), rate_index=np.empty(0, int), n_done=np.empty(0, int),
                         mu_grid=mu_grid, nu_grid=nu_grid,
                         seed=cfg["seed"], alpha=cfg["alpha"], scan_range=ts["scan_range"],
                         scan_size=ts["scan_size"], focus=ts_focus,
                         **{key: np.empty((0, len(mu_grid), len(nu_grid), 0)) for key in RAW_KEYS})
        width = saved["lrs"].shape[-1]
        if width < n_mc:  # widen every rate's toy axis; toys not yet thrown are NaN
            for key in RAW_KEYS:
                saved[key] = np.pad(saved[key], ((0, 0),) * 3 + ((0, n_mc - width),), constant_values=np.nan)
        if row is None:
            saved["rates"] = np.append(saved["rates"], rate)
            saved["rate_index"] = np.append(saved["rate_index"], rate_index)
            saved["n_done"] = np.append(saved["n_done"], 0)
            for key in RAW_KEYS:
                saved[key] = np.concatenate([saved[key], np.full((1,) + saved[key].shape[1:], np.nan)])
            row = len(saved["rates"]) - 1
        for key in RAW_KEYS:
            saved[key][row, :, :, n_have:n_mc] = raw[key]
        saved["n_done"][row] = n_mc
        _atomic_savez(results_path, **saved)
        logger.info(f"n={rate}: {n_mc} toys per cell saved to {results_path}")
        redraw(saved, cfg, mu_grid, nu_grid, plot_path)


if __name__ == "__main__":
    main()
