"""Thin entry point, as run_qr_size_vs_asymptotic.py: run THIS instead of iqn_size_vs_asymptotic.py, so the
joblib workers import the driver's module rather than re-pickling functions defined in __main__."""
from iqn_size_vs_asymptotic import main

if __name__ == "__main__":
    main()
