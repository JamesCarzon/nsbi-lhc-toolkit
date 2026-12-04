"""Thin entry point, as run_qr_size_vs_asymptotic.py: run THIS instead of mc_point_vs_asymptotic.py, so the
joblib workers keep their per-worker model cache (functions run from __main__ are re-pickled by value with
fresh globals)."""
from mc_point_vs_asymptotic import main

if __name__ == "__main__":
    main()
