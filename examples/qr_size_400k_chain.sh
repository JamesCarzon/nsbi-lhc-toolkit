#!/bin/bash
# 2026-10-14: extend a QR-size sweep to 400k. Usage (from an example directory):
#   qr_size_400k_chain.sh <own shard path> <own seed> <n_jobs> <other shard path> <merged pool> <shard>...
# Generates this host's shard (50k), waits for the other host's shard (50k), merges the listed shards into
# the 400k pool, resumes the sweep (only the new size is fitted) and redraws the figures + figure data.
set -u
OWN=$1; SEED=$2; NJ=$3; OTHER=$4; POOL=$5; shift 5
P=/home/jcarzon/miniconda3/envs/fair2/bin/python
rows() { [ -f "$1" ] && echo $(( $(wc -l < "$1") - 1 )) || echo 0; }
echo "own shard $OWN ($(date -u))"
$P -u scripts/quantile_regression/run_train_quantile_regression.py --config config.pipeline.yaml --samples_only \
  --seed $SEED --n_samples 50000 --n_jobs $NJ --results_path $OWN > ${OWN%.csv}.log 2>&1 || { echo "own shard failed"; exit 1; }
echo "waiting for $OTHER ($(date -u))"
until [ "$(rows $OTHER)" -ge 50000 ]; do
  grep -q Traceback ${OTHER%.csv}.log 2>/dev/null && { echo "other shard failed ($(date -u))"; exit 1; }
  sleep 30
done
sleep 30
echo "merging ($(date -u))"
$P scripts/quantile_regression/merge_qr_shards.py --shards "$@" --output $POOL || exit 1
echo "QR sweep ($(date -u))"
$P -u scripts/run_qr_size_vs_asymptotic.py --stage qr --n_jobs $NJ || exit 1
echo "plots ($(date -u))"
$P -u scripts/run_qr_size_vs_asymptotic.py --stage plot --n_jobs 8 || exit 1
echo "done ($(date -u))"
