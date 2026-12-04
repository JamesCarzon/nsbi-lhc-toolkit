#!/bin/bash
# Rerun of the asymptotic construction studies (2026-10-08: no nuisance constraint, nu fit range
# gmm_analytic.NU_FIT_RANGE, Asimov-width cutoff C_S) at the given yield scales (default: 1 only;
# the full set is 1 2 4 0.5 0.25 8 0.125 0.0625). One scan per
# toy serves all three approximations (C_A, C_B, C_S); every step resumes. No QR: the QR comparison
# figure is skipped (with a warning) until QR models are retrained under the new model settings.
#
# Afterwards: python -u scripts/asymptotic/compare_construction.py --config config.pipeline.yaml
#
# Usage: ./run_full_rerun.sh [n_jobs] [scale ...]   (defaults: 26, scale 1)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="/home/jcarzon/miniconda3/envs/fair2/bin/python"
CONFIG="config.pipeline.yaml"
N_JOBS="${1:-26}"
shift || true
SCALES=("${@:-1}")

for scale in "${SCALES[@]}"; do
    echo; echo "=== asymptotic construction study, yield scale $scale ($(date)) ==="
    "$PYTHON" -u scripts/asymptotic/run_construction_study.py --config "$CONFIG" \
        --yield_scale "$scale" --approximation wide product asimov --n_jobs "$N_JOBS"
done
echo; echo "Scales ${SCALES[*]} complete ($(date))."
