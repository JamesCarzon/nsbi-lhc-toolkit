#!/bin/bash
cd /home/jcarzon/research/nsbi-lhc-toolkit/examples/gaussian_mixture_spike_slab
echo "=== spike-and-slab NRE training (ghidorah1) ==="
date
/home/jcarzon/miniconda3/envs/fair2/bin/python -u scripts/neural_likelihood_ratio_estimation.py --config config.pipeline.yaml
echo "exit code: $?"
date
