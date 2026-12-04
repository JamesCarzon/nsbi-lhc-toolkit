#!/bin/bash
# Asymptotic construction studies (scripts/asymptotic/run_construction_study.py) at every yield scale
# of the cutoff study (config sample_size_scaling_study.scales), paired toy by toy with the QR runs.
# One scan per toy serves all three approximations, wide-focus (C_A), Gaussian-product (C_B) and
# Asimov-width (C_S); each approximation's results file resumes on its own, so an approximation can be
# added at a scale that already has the others.
#
# Usage: ./run_asymptotic_construction_scales.sh [n_jobs]   (default 18)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="/home/jcarzon/miniconda3/envs/fair2/bin/python"
CONFIG="config.pipeline.yaml"
N_JOBS="${1:-18}"

for scale in 1 2 4 0.5 0.25 8 0.125 0.0625; do
    echo "=== yield scale $scale ($(date)) ==="
    "$PYTHON" -u scripts/asymptotic/run_construction_study.py --config "$CONFIG" \
        --yield_scale "$scale" --approximation wide product asimov --n_jobs "$N_JOBS"
done
echo "All scales complete ($(date))."
