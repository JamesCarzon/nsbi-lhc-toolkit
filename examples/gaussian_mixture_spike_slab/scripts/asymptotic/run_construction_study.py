"""Thin entry point -- run THIS instead of construction_study.py directly. Same reasoning as
../quantile_regression/run_construction_study.py: running the target script directly makes its module
__main__, so loky workers can't reference its functions (_process_one_toy, _get_cached_model) by name
and instead re-pickle them "by value" with disconnected globals on every dispatch, breaking the
per-worker model cache (_worker_cache). Importing construction_study as a real, by-name module lets
cloudpickle reference its functions by reference instead.
"""
from construction_study import main

if __name__ == "__main__":
    main()
