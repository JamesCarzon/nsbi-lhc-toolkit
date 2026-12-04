#!/usr/bin/env bash
#
# Runs the FAIR Universe Higgs->tautau example pipeline (scripts/**/*.py) in order,
# using the already-downloaded dataset instead of re-downloading it.
#
# Usage:
#   ./run_pipeline.sh [start_step]
#
# start_step (optional) is one of the STEPS names below; the pipeline resumes
# from that step onward. Default: run every step from the beginning.
#
# Each step trains a single model per process/systematic (no ensembling),
# using the config.pipeline.yaml settings as-is otherwise.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Mirror all output (stdout + stderr, including from each step's python
# process) to a timestamped file under logs/, in addition to the console.
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE"

PYTHON="/home/jcarzon/miniconda3/envs/fair2/bin/python"
CONFIG="config.pipeline.yaml"

# Already-downloaded dataset (contains the .parquet + *_metadata.json files).
LOCAL_DATASET_DIR="${LOCAL_DATASET_DIR:-/scratch/jcarzon/FAIR_Universe_dataset}"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: python not found at $PYTHON" >&2
    exit 1
fi

# HiggsML.datasets.download_dataset() skips downloading if ./data already
# exists in the current working directory, so point it at the local copy.
if [[ ! -e "$SCRIPT_DIR/data" ]]; then
    echo "Linking local dataset: $LOCAL_DATASET_DIR -> $SCRIPT_DIR/data"
    ln -s "$LOCAL_DATASET_DIR" "$SCRIPT_DIR/data"
fi

STEPS=(data_loader data_preprocessing preselection_network density_ratio_training systematics_training data_nn_eval parameter_fitting toy_study train_quantile_regression construction_study focus_std_df_panels asymptotic_construction qr_size_study)

START_STEP="${1:-data_loader}"
if [[ ! " ${STEPS[*]} " =~ " ${START_STEP} " ]]; then
    echo "ERROR: unknown start step '$START_STEP'. Valid steps: ${STEPS[*]}" >&2
    exit 1
fi

run_step=false
for step in "${STEPS[@]}"; do
    if [[ "$step" == "$START_STEP" ]]; then
        run_step=true
    fi
    [[ "$run_step" == false ]] && continue

    echo
    echo "==================================================================="
    echo "STEP: $step  ($(date))"
    echo "==================================================================="

    case "$step" in
        data_loader)
            "$PYTHON" -u scripts/data_loader.py --config "$CONFIG"
            ;;
        data_preprocessing)
            "$PYTHON" -u scripts/data_preprocessing.py --config "$CONFIG"
            ;;
        preselection_network)
            "$PYTHON" -u scripts/preselection_network.py --config "$CONFIG"
            ;;
        density_ratio_training)
            # No --process/--ensemble_index: trains one model per basis process.
            "$PYTHON" -u scripts/neural_likelihood_ratio_estimation.py --config "$CONFIG"
            ;;
        systematics_training)
            # No --process/--systematic/--direction/--ensemble_index: trains one
            # model per process x systematic x direction combination.
            "$PYTHON" -u scripts/systematic_uncertainty_training.py --config "$CONFIG" --train
            ;;
        data_nn_eval)
            "$PYTHON" -u scripts/data_nn_eval.py --config "$CONFIG"
            ;;
        parameter_fitting)
            "$PYTHON" -u scripts/parameter_fitting.py --config "$CONFIG"
            ;;
        toy_study)
            "$PYTHON" -u scripts/toy_study.py --config "$CONFIG" --skip_scans
            ;;
        train_quantile_regression)
            "$PYTHON" -u scripts/quantile_regression/run_train_quantile_regression.py --config "$CONFIG"
            ;;
        construction_study)
            # Must run the run_*.py wrapper, not perform_construction_study.py
            # directly -- see run_construction_study.py's docstring: running
            # the latter as __main__ breaks joblib/loky's per-worker model
            # caching, causing every worker to rebuild its ~2GB JAX model on
            # nearly every toy instead of once. Confirmed empirically: running
            # perform_construction_study.py directly here reopened
            # config_fit_histogram.yml thousands of times in under an hour
            # and eventually crashed the whole process with a fatal
            # "pthread_create failed: Resource temporarily unavailable" once
            # the leaked per-rebuild JAX/XLA thread pools exhausted the OS.
            "$PYTHON" -u scripts/quantile_regression/run_construction_study.py --config "$CONFIG"
            ;;
        focus_std_df_panels)
            # TODO.txt focus-function exploration: 4-panel-by-df figures, one per
            # fixed focus std dev, read from construction_study's summary CSV.
            "$PYTHON" -u scripts/quantile_regression/plot_focus_std_df_panels.py --config "$CONFIG"
            ;;
        asymptotic_construction)
            # construction_study with asymptotic cutoffs in place of QR, paired
            # toy by toy with the QR run (same seeds and grid): Wilks for LRS,
            # the Asimov-width cutoff C_S for FTS.
            "$PYTHON" -u scripts/asymptotic/run_construction_study.py --config "$CONFIG" --approximation asimov
            ;;
        qr_size_study)
            # QR vs. Asimov-width (C_S; Wilks for LRS) cutoff estimation as a
            # function of QR training-set size, scored against high-statistics
            # MC at the nominal sample size. Needs train_quantile_regression's pool.
            "$PYTHON" -u scripts/run_qr_size_vs_asymptotic.py --config "$CONFIG"
            ;;
    esac
done

echo
echo "Pipeline complete."
