"""data_loader.py analog: generates the ROOT ntuples config_fit_nsbi.yml /
config_fit_histogram.yml expect, by sampling directly from the analytic GMM
density in gmm_analytic.py -- no download/HiggsML step needed, this example's
"physics simulator" is the closed-form model in ../model.tex.

Produces, per basis sample ("pos", "neg"):
  - dataset_nominal.root : templated at nu0=0 (config's Systematics.Nominal)
  - dataset_nu_up.root   : templated at nu0 + delta (nu = 0.5)
  - dataset_nu_dn.root   : templated at nu0 - delta (nu = -0.5)

Only "neg" (background) actually depends on nu (its mean shifts); "pos"
(signal) is nu-independent, but is still generated for all three
variations for pipeline uniformity -- its nu_up/nu_dn trees are identical
to nominal.

Each event carries:
  - x1        : the raw 1D coordinate (the only observable in this design --
                see gmm_analytic.py's module docstring)
  - weights   : per-event weight, set so that summing "pos"'s weights gives
                50 and "neg"'s gives 1000 at mu=1 -- matching model.tex's
                mu/20 : 1 mixture weights once NormFactor `mu` (Nominal=1)
                multiplies "pos"'s total normalization (see
                config_fit_nsbi.yml), so that
                sbi_parametric_model.throw_toy's Poisson-total-count draw
                (see the parent example's KNOWN_ISSUES.md "flat mu
                likelihood" entry) fluctuates around the intended yields,
                not around ~1. IMPORTANT: this makes the built model an
                *extended* (Poisson-count) likelihood, not a literal
                fixed-N formulation -- total event count fluctuates around
                1050 rather than being exactly fixed.

This variant differs from the parent `gaussian_mixture` example: "pos"
(signal) and "neg" (background) have DIFFERENT means and DIFFERENT scales,
with only "neg"'s mean depending on the nuisance `nu` -- see
gmm_analytic.py's module docstring for the full geometry and why this keeps
the density ratio globally bounded. Unlike an earlier version of this
variant, there is no second dimension and no derived projection -- `x1`
itself is binned directly, since it's already the full/sufficient
statistic for a 1D observable.
"""

import argparse
import logging

import numpy as np
import pandas as pd
import yaml

from nsbi_common_utils.datasets import save_dataframe_as_root

import gmm_analytic

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# NU0/NU_DELTA live in gmm_analytic.py (shared with validate_nre_against_analytic.py
# so the two can never drift apart again -- see KNOWN_ISSUES.md's first entry for
# the incident where they did).
NU0 = gmm_analytic.NU0
NU_DELTA = gmm_analytic.NU_DELTA

# Nominal (mu=1) event yields: 50 signal, 1000 background -- see
# gmm_analytic.py and model.tex. "pos"/"neg"'s raw (pre-NormFactor) total
# weights are set to these directly (not 1/100 and 1 -- see the parent
# example's KNOWN_ISSUES.md for why an un-scaled version was a real bug: it
# made throw_toy's Poisson-total-count draw fluctuate around ~1 event
# instead of ~1000+, making mu almost totally unconstrained).
POS_RAW_NORM = 50.0
NEG_RAW_NORM = 1000.0


def parse_args():
    parser = argparse.ArgumentParser(description="Simulate GMM basis-sample datasets.")
    parser.add_argument("--config", type=str, default="config.pipeline.yaml")
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_component_dataframe(n_events: int, nu: float, process: str, raw_norm: float,
                              rng: np.random.Generator) -> pd.DataFrame:
    x = gmm_analytic.sample_component(n_events, nu, process, rng)
    # float32: the ONNX-exported density-ratio models expect float32 inputs
    # (training/eval elsewhere in nsbi_common_utils uses float32 branches);
    # numpy's default float64 here would fail at ONNX inference time.
    df = pd.DataFrame({"x1": x.astype(np.float32)})
    df["weights"] = np.float32(raw_norm / n_events)
    return df


def main():
    args = parse_args()
    config = load_config(args.config)["simulate_gmm"]

    seed = config["seed"]
    n_events_per_sample = config["n_events_per_sample"]
    output_dir = config["output"]["dir"]
    if not output_dir.endswith("/"):
        output_dir += "/"

    rng = np.random.default_rng(seed)

    variations = {
        "nominal": NU0,
        "nu_up": NU0 + NU_DELTA,
        "nu_dn": NU0 - NU_DELTA,
    }

    for variation_name, nu in variations.items():
        logger.info(f"Simulating variation '{variation_name}' at nu={nu:.6f}")

        df_pos = make_component_dataframe(n_events_per_sample, nu, "pos", POS_RAW_NORM, rng)
        df_neg = make_component_dataframe(n_events_per_sample, nu, "neg", NEG_RAW_NORM, rng)

        out_path = f"{output_dir}dataset_{variation_name}.root"
        save_dataframe_as_root(df_pos, out_path, tree_name="tree_pos")
        # save_dataframe_as_root recreates the file -- write the second tree
        # into the same (now-existing) file by hand, mirroring
        # datasets._save_region_datasets's "preserve other existing trees"
        # pattern.
        import uproot
        import awkward as ak
        with uproot.update(out_path) as f:
            f["tree_neg"] = ak.Array({col: df_neg[col].values for col in df_neg.columns})

        logger.info(f"Wrote {out_path} (tree_pos: {len(df_pos)} events, tree_neg: {len(df_neg)} events)")

    logger.info("simulate_gmm workflow completed successfully.")


if __name__ == "__main__":
    main()
