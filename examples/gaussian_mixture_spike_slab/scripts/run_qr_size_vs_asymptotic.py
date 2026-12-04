"""Thin entry point -- run THIS instead of qr_size_vs_asymptotic.py directly, so the joblib workers keep
their per-worker model cache (functions run from __main__ are re-pickled by value with fresh globals)."""
from qr_size_vs_asymptotic import main

if __name__ == "__main__":
    main()
