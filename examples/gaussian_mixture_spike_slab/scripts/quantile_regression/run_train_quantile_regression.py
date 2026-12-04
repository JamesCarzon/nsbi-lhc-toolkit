"""Thin entry point -- run THIS instead of train_quantile_regression.py directly. Run as __main__, the
joblib workers re-pickle _process_one_sample by value with disconnected globals, so the per-worker model
cache never hits and the model is rebuilt for every sample (the 2026-10-08 pool logged 300000 builds for
100000 samples)."""
from train_quantile_regression import main

if __name__ == "__main__":
    main()
