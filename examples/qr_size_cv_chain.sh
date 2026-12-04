#!/bin/bash
# 2026-10-14: CV-tuned QR-size sweep, one host's share. Usage:
#   qr_size_cv_chain.sh <tag> <n_jobs> "<FAIR sizes>" "<GMM sizes>"
# For each experiment: tune (5-fold CV over the qr_size_study.cv candidates on replicate 0's training set),
# then one tuned model per (size, statistic): the selected settings refitted on replicate 0's full training set
# (--n_reps 1), for the given sizes, writing *_part-<tag> files. Plot afterwards with --cv --stage plot.
set -u
TAG=$1; NJ=$2; FS=$3; GS=$4
P=/home/jcarzon/miniconda3/envs/fair2/bin/python
E=/home/jcarzon/research/nsbi-lhc-toolkit/examples
run() {  # <example dir> <sizes> <log dir>
  cd $E/$1 || return 1
  for st in tune qr; do
    echo "$1 $st sizes $2 ($(date -u))"
    $P -u scripts/run_qr_size_vs_asymptotic.py --cv --stage $st --sizes $2 --part $TAG --n_jobs $NJ --n_reps 1 \
      > $3/cv_${st}_part-${TAG}_20261014.log 2>&1 || { echo "$1 $st failed ($(date -u))"; return 1; }
  done
}
run FAIR_universe_Higgs_tautau "$FS" $E/FAIR_universe_Higgs_tautau/output/qr_size_study/logs || exit 1
run gaussian_mixture_spike_slab "$GS" $E/gaussian_mixture_spike_slab/logs || exit 1
echo "done ($(date -u))"
