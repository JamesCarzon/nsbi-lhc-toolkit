"""GMM-only bonus script (no analog in the Higgs example, which has no
ground truth): compares trained density-ratio estimators against the known
analytic ratio from gmm_analytic.py, on a grid of x1. Two things get
validated:

  1. The NOMINAL ratio r_pos(x) = p_pos(x; nu0) / p_neg(x; nu0), trained by
     neural_likelihood_ratio_estimation.py.
  2. The SYSTEMATIC ratio r_nu_up/dn(x) = p_pos_or_neg(x; nu_shift) /
     p_pos_or_neg(x; nu0), trained by systematic_uncertainty_training.py --
     this is the one that matters most: it directly checks whether the
     NormPlusShape interpolation's Up/Dn templates (placed at nu0 +- delta,
     see gmm_analytic.NU_DELTA / KNOWN_ISSUES.md) are themselves
     well-estimated, before even getting to the interpolation in between.

For each ratio, two residual summaries are reported:
  - a UNIFORM grid over [-extent, extent] (also plotted) -- easy to look
    at, but dominated by the sparse tails where there's ~no training data
    AND ~no likelihood weight, so its residual can look alarming while being
    practically irrelevant.
  - a DENSITY-WEIGHTED sample drawn from the actual mixture at (mu=1, nu0) --
    residual there is what actually matters for fit quality, since it's
    weighted by where an observed/toy dataset's events actually land.
Trust the density-weighted number over the grid one when deciding whether
training quality is "good enough".

Run this right after the first neural_likelihood_ratio_estimation.py +
systematic_uncertainty_training.py pass, before investing in the full
toy/QR/construction studies (see ../README.md). NSBI training itself is
currently out of scope for this example (histogram-only, see README.md) --
this script has no models to load until that resumes.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import mplhep as hep
import yaml

import nsbi_common_utils
import gmm_analytic

hep.style.use(hep.style.ATLAS)

NU0 = gmm_analytic.NU0
NU_DELTA = gmm_analytic.NU_DELTA


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare trained NRE density ratios to the analytic GMM ground truth."
    )
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    parser.add_argument("--grid_size", type=int, default=400,
                         help="Number of points in the x1 evaluation grid.")
    parser.add_argument("--extent", type=float, default=30.0,
                         help="Evaluation grid spans [-extent, extent]. Background's "
                              "std is 5 around a mean of up to ~2.5, so this needs to "
                              "comfortably cover several background widths.")
    parser.add_argument("--n_realistic", type=int, default=20000,
                         help="Number of mixture-sampled points for the density-weighted residual.")
    return parser.parse_args()


def _load_ratio_model(models_dir, process, ensemble_index_label=""):
    path_to_scaler = os.path.join(models_dir, f"model_scaler{ensemble_index_label}.bin")
    path_to_model = os.path.join(models_dir, f"model{ensemble_index_label}.onnx")
    return nsbi_common_utils.training.load_trained_model(path_to_model, path_to_scaler)


def _eval_trained_ratio(scaler, model_NN, x_grid, features):
    import pandas as pd
    # float32: the ONNX-exported models expect float32 inputs (see
    # simulate_gmm.py's identical cast for why float64 fails at inference time).
    df = pd.DataFrame({features[0]: x_grid.astype(np.float32)})
    score = nsbi_common_utils.training.predict_with_model(df, scaler, model_NN)
    return nsbi_common_utils.training.convert_score_to_ratio(score)


def _report_weighted_residual(scaler, model_NN, x_realistic, true_log_ratio_fn, label):
    """Residual on points drawn from the actual mixture -- what matters for
    fit quality, unlike the uniform grid's residual (dominated by sparse,
    low-weight tails)."""
    trained_ratio = _eval_trained_ratio(scaler, model_NN, x_realistic, ["x1"])
    resid = np.log(np.clip(trained_ratio, 1e-12, None)) - true_log_ratio_fn(x_realistic)
    abs_resid = np.abs(resid)
    print(f"  [density-weighted] {label}: mean|resid|={abs_resid.mean():.4f}, "
          f"median={np.median(abs_resid):.4f}, p90={np.percentile(abs_resid, 90):.4f}  "
          f"(log-ratio units -- e.g. 0.24 ~ 27% typical multiplicative error)")


def _plot_ratio_comparison(x_grid, trained_ratio, true_ratio, title, out_path):
    trained_log = np.log(np.clip(trained_ratio, 1e-12, None))
    true_log = np.log(np.clip(true_ratio, 1e-12, None))
    residual = trained_log - true_log

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(x_grid, true_log, label="true", lw=2)
    axes[0].plot(x_grid, trained_log, label="trained", lw=1.5, ls="--")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("log(ratio)")
    axes[0].legend()

    axes[1].plot(x_grid, residual, color="firebrick")
    axes[1].axhline(0, color="black", lw=0.8, ls=":")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("trained - true (residual)")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}  (max |residual| = {np.abs(residual).max():.4f}, "
          f"mean |residual| = {np.abs(residual).mean():.4f})")


def main():
    args = parse_args()
    config = load_config(args.config)
    nre_cfg = config["neural_likelihood_ratio_estimation"]
    syst_cfg = config["systematic_uncertainty"]

    features = ["x1"]
    x_grid = np.linspace(-args.extent, args.extent, args.grid_size)

    # Density-weighted evaluation points: drawn from the actual mixture at
    # (mu=1, nu0), i.e. where an observed/toy dataset's events actually land.
    rng = np.random.default_rng(0)
    x_realistic = gmm_analytic.sample_mixture(args.n_realistic, 1.0, NU0, rng)

    plots_dir = os.path.join(config["parameter_fitting"]["output"]["plots_dir"], "..", "validate_nre")

    saved_data_path = nre_cfg["saved_data_path"]
    nominal_dir = os.path.join(saved_data_path, nre_cfg["output_training_dir"])
    syst_dir = os.path.join(saved_data_path, syst_cfg["output_training_dir"])

    # --- (1) Nominal ratio: pos vs neg, at nu0 ---
    for process in ["pos", "neg"]:
        models_dir = os.path.join(nominal_dir, f"output_model_params_{process}")
        scaler, model_NN = _load_ratio_model(models_dir, process)
        trained_ratio = _eval_trained_ratio(scaler, model_NN, x_grid, features)

        # ground truth: p_process(x; nu0) / p_reference(x; nu0), reference = "neg"
        def true_log_ratio(x, process=process):
            return np.asarray(gmm_analytic.component_logpdf(x, NU0, process)) - \
                np.asarray(gmm_analytic.component_logpdf(x, NU0, "neg"))
        true_ratio = np.exp(true_log_ratio(x_grid))

        _plot_ratio_comparison(
            x_grid, trained_ratio, true_ratio,
            title=f"Nominal ratio: {process} / neg (nu0={NU0:.3f})",
            out_path=os.path.join(plots_dir, f"nominal_ratio_{process}.png"),
        )
        _report_weighted_residual(scaler, model_NN, x_realistic, true_log_ratio, f"nominal {process}/neg")

    # --- (2) Systematic ratios: p(x; nu_shift) / p(x; nu0), same process --
    # -- Up/Dn templated at nu0 +- NU_DELTA (see gmm_analytic.py), NOT the
    # domain edges -- must match simulate_gmm.py's actual templating or this
    # check silently validates against the wrong ground truth (this happened
    # once already: this dict used to hardcode the old {0, pi/2} edges after
    # NU_DELTA was narrowed -- see KNOWN_ISSUES.md).
    nu_shift = {"Up": NU0 + NU_DELTA, "Dn": NU0 - NU_DELTA}
    for process in ["pos", "neg"]:
        for direction, nu_dir in nu_shift.items():
            models_dir = os.path.join(syst_dir, f"output_model_params_{process}_nu_{direction}")
            scaler, model_NN = _load_ratio_model(models_dir, process)
            trained_ratio = _eval_trained_ratio(scaler, model_NN, x_grid, features)

            def true_log_ratio(x, process=process, nu_dir=nu_dir):
                return np.asarray(gmm_analytic.component_logpdf(x, nu_dir, process)) - \
                    np.asarray(gmm_analytic.component_logpdf(x, NU0, process))
            true_ratio = np.exp(true_log_ratio(x_grid))

            _plot_ratio_comparison(
                x_grid, trained_ratio, true_ratio,
                title=f"Systematic ratio: {process}, nu {direction} (nu={nu_dir:.3f}) / nu0",
                out_path=os.path.join(plots_dir, f"syst_ratio_{process}_nu_{direction}.png"),
            )
            _report_weighted_residual(scaler, model_NN, x_realistic, true_log_ratio,
                                       f"systematic {process} nu_{direction}")

    print("validate_nre_against_analytic workflow completed. Inspect residual panels above "
          "before trusting fit results away from nu0.")


if __name__ == "__main__":
    main()
