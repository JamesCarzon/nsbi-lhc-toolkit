#!/bin/bash
# 2026-10-15: once every host's CV chain is done, draw the CV-tuned QR-size figures (+ figure data, tuned
# parameter table) for both experiments.
E=/home/jcarzon/research/nsbi-lhc-toolkit/examples
P=/home/jcarzon/miniconda3/envs/fair2/bin/python
cd $E
until [ $(grep -l "^done (" qr_size_cv_chain_{l11,l10,gh2,l9}_20261014.log 2>/dev/null | wc -l) -eq 4 ]; do
  grep -q "failed" qr_size_cv_chain_{l11,l10,gh2,l9}_20261014.log 2>/dev/null && { echo "a chain failed ($(date -u))"; exit 1; }
  sleep 120
done
for ex in FAIR_universe_Higgs_tautau gaussian_mixture_spike_slab; do
  echo "plot $ex ($(date -u))"
  (cd $E/$ex && $P -u scripts/run_qr_size_vs_asymptotic.py --cv --stage plot --n_jobs 8) || { echo "plot $ex failed"; exit 1; }
done
echo "done ($(date -u))"
