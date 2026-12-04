"""Thin entry point for five_sigma_cutoffs.py (as scripts/run_mc_point_vs_asymptotic.py): run THIS, so the joblib
workers keep their per-worker model cache (functions run from __main__ are re-pickled by value with fresh globals)."""
from five_sigma_cutoffs import main

if __name__ == "__main__":
    main()
