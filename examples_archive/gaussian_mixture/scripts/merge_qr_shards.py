"""
Merge sharded train_quantile_regression.py sample CSVs (each produced
independently, e.g. on separate machines via --samples_only with a
distinct --seed/--results_path) into one combined samples CSV, reassigning
sample_index to avoid collisions across shards (each shard restarts at 0).

Usage:
    python scripts/merge_qr_shards.py --shards shard1.csv shard2.csv ... --output output/train_quantile_regression/samples.csv

After merging, a normal (no flags) train_quantile_regression.py run will
see every sample already recorded and jump straight to QR training + plots.

Verbatim copy of FAIR_universe_Higgs_tautau/scripts/merge_qr_shards.py --
fully generic, no example-specific code.
"""

import argparse
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge sharded train_quantile_regression.py sample CSVs into one, "
                     "reassigning sample_index to avoid cross-shard collisions."
    )
    parser.add_argument("--shards", nargs="+", required=True, help="Paths to shard CSV files to merge.")
    parser.add_argument("--output", required=True, help="Path to write the merged CSV.")
    return parser.parse_args()


def main():
    args = parse_args()

    dfs = [pd.read_csv(p) for p in args.shards]
    merged = pd.concat(dfs, ignore_index=True)
    merged["sample_index"] = range(len(merged))
    merged.to_csv(args.output, index=False)

    print(f"Merged {len(dfs)} shards ({[len(d) for d in dfs]} rows) into {args.output}: "
          f"{len(merged)} total rows")


if __name__ == "__main__":
    main()
