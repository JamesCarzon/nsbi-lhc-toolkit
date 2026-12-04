"""Thin entry point -- run THIS instead of diagnose_location_bias.py directly, so loky workers reference the task
functions by module name instead of re-pickling them by value from __main__ (see
../../FAIR_universe_Higgs_tautau/scripts/quantile_regression/run_construction_study.py)."""
from diagnose_location_bias import main

if __name__ == "__main__":
    main()
