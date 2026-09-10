"""Thin entry point -- run THIS instead of perform_construction_study.py directly.

Running perform_construction_study.py directly makes its module __main__ --
but each loky worker's OWN bootstrap process also uses __main__ for itself,
so worker processes never actually have "perform_construction_study.py" as
an importable module. cloudpickle then has no choice but to pickle every
function defined there "by value" on each task dispatch, reconstructing it
with a fresh, disconnected globals dict every single call. That silently
broke the per-worker caching (_worker_cache, _build_semaphore) entirely --
confirmed empirically: every toy was rebuilding the full ~12s model from
scratch instead of reusing the cached one, which was the dominant cost
behind the whole construction study running far slower than expected.

Importing perform_construction_study as a real, by-name module (as this
wrapper does) lets cloudpickle reference its functions BY REFERENCE
instead, so a worker's repeated calls correctly share the same persistent
module-level globals.
"""
from perform_construction_study import main

if __name__ == "__main__":
    main()
