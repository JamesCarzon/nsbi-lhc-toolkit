"""Thin entry point -- run THIS instead of qr_size_vs_asymptotic.py directly, so the joblib workers keep
their per-worker model cache (see quantile_regression/run_train_quantile_regression.py)."""
from qr_size_vs_asymptotic import main

if __name__ == "__main__":
    main()
