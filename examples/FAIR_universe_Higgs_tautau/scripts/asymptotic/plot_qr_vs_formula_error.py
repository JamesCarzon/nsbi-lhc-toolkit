"""Compares two ways of getting a test-statistic critical value against the
true (Monte-Carlo) quantile, as a function of sample size (the `scale`
sweep from sample_size_scaling.py), for LRS and FTS both:

  - "formula": the asymptotic plug-in cutoff -- for LRS this is the plain
    Wilks approximation (a fixed chi2_k critical value, no correction at
    all, since LRS has no focus function); for FTS it's the eq.-9-style
    plug-in (chi2_crit + log 2pi - log J_e + 2*log(f(mu0))), exactly as computed in
    sample_size_scaling.py's compute_relmse.
  - "QR": the quantile-regression critical value from
    train_quantile_regression.py's models -- trained ONLY at the NOMINAL
    sample size (scale=1.0), so this asks how badly a fixed, nominal-scale
    calibration degrades when applied at smaller sample sizes (using the
    toy's true (mu, TES) as a stand-in for the (mu, TES_hat) features the
    QR model was actually trained on, since sample_size_scaling.py
    doesn't record the restricted-MLE TES at the null point).

Both are scored the same way as compute_relmse: relative MSE against Q_MC,
pooled over the true (mu, TES) grid, so "formula error" and "QR error" are
directly comparable to each other and across scales. FTS variants are
averaged into one representative curve (16 focus configs); LRS is plotted
separately since it has no focus/QR-vs-eq9 distinction to average over.

Can be run at any point while sample_size_scaling.py is still
running -- only scales that have completed so far will appear.
"""
import argparse
import logging
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mplhep as hep
from catboost import CatBoostRegressor
from scipy import stats

from nsbi_common_utils.trunct import trunct
import sys
# Shared modules (toy_study, ...) live one level up, in scripts/; the QR modules this study reuses
# (train_quantile_regression, perform_construction_study) in scripts/quantile_regression/.
_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [_SCRIPTS_DIR, os.path.join(_SCRIPTS_DIR, "quantile_regression")]

from toy_study import load_config, load_statistics_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)

CHI2_CRIT = {1: 1.0, 2: 4.0}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot QR-vs-formula error against Q_MC, vs. sample size, for LRS and FTS."
    )
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    return parser.parse_args()


def compute_errors(df, statistics_cfg, qr_models):
    """Per (scale, name, level) relative MSE of both the formula-based and
    QR-based cutoffs against Q_MC, pooled over the true (mu, TES) grid."""
    rows = []
    for scale, df_scale in df.groupby("scale"):
        cell = df_scale.groupby(["mu_true", "tes_true"])
        log_je = cell["log_je"].mean()

        for name, cfg in statistics_cfg.items():
            focus = trunct(**cfg) if cfg is not None else None
            qr = qr_models[name]

            sq_err_formula, sq_err_qr, mc_sq = [], [], []
            for (mu_true, tes_true), group in cell:
                f0 = focus.pdf(mu_true) if focus is not None else 1.0
                crit_pred = qr.predict([[mu_true, tes_true]])[0]  # (n_alpha,)

                for i, (sigma, chi2_crit) in enumerate(CHI2_CRIT.items()):
                    q_mc = np.quantile(group[f"{name}_at_null"], stats.chi2.cdf(chi2_crit, 1))
                    if focus is not None:
                        q_formula = chi2_crit + np.log(2 * np.pi) - log_je.loc[(mu_true, tes_true)] + 2 * np.log(f0)
                    else:
                        q_formula = chi2_crit  # plain Wilks -- no plug-in correction for LRS
                    q_qr = crit_pred[i]

                    sq_err_formula.append((q_mc - q_formula) ** 2)
                    sq_err_qr.append((q_mc - q_qr) ** 2)
                    mc_sq.append(q_mc ** 2)

            rows.append({
                "scale": scale, "name": name,
                "relmse_formula": float(np.mean(sq_err_formula) / np.mean(mc_sq)),
                "relmse_qr": float(np.mean(sq_err_qr) / np.mean(mc_sq)),
            })
    return pd.DataFrame(rows)


def make_figure(errors, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    lrs = errors[errors["name"] == "LRS"].sort_values("scale")
    axes[0].plot(lrs["scale"], lrs["relmse_formula"], color="gray", marker="o", markersize=4,
                 label="formula (Wilks)")
    axes[0].plot(lrs["scale"], lrs["relmse_qr"], color="tab:red", marker="s", markersize=4,
                 label="QR (trained at scale=1.0)")
    axes[0].set_title("LRS", fontsize=12)

    fts = errors[errors["name"] != "LRS"].groupby("scale")[["relmse_formula", "relmse_qr"]].mean().reset_index()
    axes[1].plot(fts["scale"], fts["relmse_formula"], color="gray", marker="o", markersize=4,
                 label="formula (eq. 9)")
    axes[1].plot(fts["scale"], fts["relmse_qr"], color="tab:blue", marker="s", markersize=4,
                 label="QR (trained at scale=1.0)")
    axes[1].set_title("FTS (mean over 16 focus configs)", fontsize=12)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("sample-size scale (fraction of nominal)", fontsize=11)
        ax.legend(fontsize=9, frameon=False)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Relative MSE of cutoff vs. $Q_{MC}$", fontsize=11)

    fig.suptitle("QR vs. asymptotic-formula cutoff error vs. sample size (Higgs-tautau)", fontsize=13, y=1.02)
    fig.tight_layout(pad=1.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.splitext(out_path)[0] + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {out_path}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    ss_cfg = cfg["sample_size_scaling_study"]
    qr_cfg = cfg["train_quantile_regression"]

    statistics_cfg = load_statistics_config(ss_cfg["test_statistics"])
    models_dir = qr_cfg["output"]["models_dir"]
    qr_models = {}
    for name in statistics_cfg:
        qr = CatBoostRegressor()
        qr.load_model(os.path.join(models_dir, f"{name}_qr_model.cbm"))
        qr_models[name] = qr

    results_path = ss_cfg["output"]["results_path"]
    df = pd.read_csv(results_path)
    logger.info(f"{len(df)} toys loaded, scales present so far: {sorted(df['scale'].unique())}")

    errors = compute_errors(df, statistics_cfg, qr_models)

    plots_dir = ss_cfg["output"]["plots_dir"]
    os.makedirs(plots_dir, exist_ok=True)
    errors.to_csv(os.path.join(plots_dir, "qr_vs_formula_error.csv"), index=False)
    make_figure(errors, os.path.join(plots_dir, "qr_vs_formula_error.pdf"))


if __name__ == "__main__":
    main()
