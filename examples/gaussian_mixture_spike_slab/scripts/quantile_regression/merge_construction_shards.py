"""
Merge sharded perform_construction_study.py results CSVs (each produced
independently, e.g. on separate machines via --seed/--results_path with a
smaller --n_toys per shard) into one combined results CSV.

Unlike merge_qr_shards.py, no column reassignment is needed: toy_index is
only used for within-run resumability (a (mu_true, nu_true, toy_index)
dedup key), so duplicate toy_index values across shards (each shard
restarts at 0) are harmless -- they refer to different toys (different
--seed) at the same grid point, and the summary aggregation groups by
(mu_true, nu_true) only, not toy_index.

Usage:
    python scripts/merge_construction_shards.py --shards shard1.csv shard2.csv ... \\
        --output output/construction_study/construction_results_nsbi.csv

After merging, a normal perform_construction_study.py run (matching total
n_toys = sum of the shards' --n_toys) will see every toy already recorded
for each grid point and jump straight to aggregation + plotting.
"""

import argparse
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge sharded perform_construction_study.py results CSVs into one."
    )
    parser.add_argument("--shards", nargs="+", required=True, help="Paths to shard CSV files to merge.")
    parser.add_argument("--output", required=True, help="Path to write the merged CSV.")
    return parser.parse_args()


def main():
    args = parse_args()

    dfs = [pd.read_csv(p) for p in args.shards]
    merged = pd.concat(dfs, ignore_index=True)
    merged.to_csv(args.output, index=False)

    print(f"Merged {len(dfs)} shards ({[len(d) for d in dfs]} rows) into {args.output}: "
          f"{len(merged)} total rows")


if __name__ == "__main__":
    main()
