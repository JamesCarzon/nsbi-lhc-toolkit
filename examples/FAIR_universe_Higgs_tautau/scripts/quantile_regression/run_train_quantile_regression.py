"""Thin entry point -- run THIS instead of train_quantile_regression.py directly (see
run_construction_study.py). Run as __main__, the joblib workers re-pickle _process_one_sample by value
with disconnected globals, so the per-worker model cache never hits and the model is rebuilt for every
sample (confirmed 2026-10-14: 6 builds for 6 samples on 2 workers)."""
from train_quantile_regression import main

if __name__ == "__main__":
    main()
