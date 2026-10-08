"""Thin entry point -- run THIS instead of sample_size_scaling.py
directly. Same reasoning as ../quantile_regression/run_construction_study.py: running the target
script directly makes its module __main__, so loky workers can't reference
its functions (_process_one_toy, _get_cached_model) by name and instead
re-pickle them "by value" with disconnected globals on every dispatch,
breaking the per-worker model cache (_worker_model_cache) entirely --
confirmed empirically here too (config_fit_histogram.yml was reopened ~10x
more often than the worker count implies when run directly).

Importing sample_size_scaling as a real, by-name module (as this
wrapper does) lets cloudpickle reference its functions BY REFERENCE, so a
worker's repeated calls correctly share the same persistent module-level
globals.
"""
from sample_size_scaling import main

if __name__ == "__main__":
    main()
