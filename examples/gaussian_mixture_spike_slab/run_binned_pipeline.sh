#!/bin/bash
# Runs the binned (histogram) pipeline only, skipping all NSBI steps
# (neural_likelihood_ratio_estimation.py, systematic_uncertainty_training.py,
# data_nn_eval.py, parameter_fitting.py -- the last currently always builds
# both hist+nsbi and would fail without trained NSBI ratios).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="/home/jcarzon/miniconda3/envs/fair2/bin/python"
CONFIG="config.pipeline.yaml"

echo "=== toy_study.py (hist only) ==="
date
"$PYTHON" -u scripts/toy_study.py --config "$CONFIG" --models hist --skip_scans
echo "toy_study exit code: $?"
date

echo
echo "=== train_quantile_regression.py (default: hist) ==="
date
"$PYTHON" -u scripts/quantile_regression/train_quantile_regression.py --config "$CONFIG"
echo "train_quantile_regression exit code: $?"
date

echo
echo "=== perform_construction_study.py (default: hist) ==="
date
# Via the run_*.py wrapper, not perform_construction_study.py directly -- see the wrapper's docstring
# (running the study module as __main__ defeats loky's per-worker model cache).
"$PYTHON" -u scripts/quantile_regression/run_construction_study.py --config "$CONFIG"
echo "perform_construction_study exit code: $?"
date

echo
echo "=== study_qr_sample_size_mse.py ==="
date
"$PYTHON" -u scripts/quantile_regression/study_qr_sample_size_mse.py --config "$CONFIG"
echo "study_qr_sample_size_mse exit code: $?"
date

echo
echo "Binned pipeline complete."
