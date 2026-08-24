import io
import os
import argparse
import logging
import numpy as np
import pandas as pd
import pyarrow as pa
import uproot
from HiggsML import datasets as _hml_datasets
from HiggsML.datasets import download_dataset
from HiggsML.systematics import systematics

import yaml

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _fast_load_data(self, selected_indices):
    """
    Drop-in replacement for HiggsML.datasets.Data.__load_data.

    The stock implementation reads each row group with .to_pandas() (which
    materializes the *entire* group, even when only a few rows are wanted)
    and repeatedly pd.concat()s the accumulator, which is O(n^2) in the
    number of row groups and fragments the heap (many small numpy arrays
    scattered across the pandas concats), so much so that the final concat
    can fail to find a single contiguous block even with plenty of total
    free memory. This version, per row group:
      - reads with use_threads=True so PyArrow decodes/decompresses using
        all available cores instead of one;
      - uses Arrow's vectorized `take` to select only the needed rows
        *before* converting to pandas, so we're not paying pandas
        conversion cost on rows we're about to discard;
      - stays in Arrow (pa.concat_tables) across row groups and only
        converts to pandas once at the very end, avoiding the repeated
        small numpy allocations that fragment the heap.
    """
    selected_indices = np.asarray(selected_indices)
    current_row = 0
    chunks = []

    for row_group_index in range(self.parquet_file.num_row_groups):
        row_group_table = self.parquet_file.read_row_group(row_group_index, use_threads=True)
        row_group_size = row_group_table.num_rows

        within_group_indices = selected_indices[
            (selected_indices >= current_row) & (selected_indices < current_row + row_group_size)
        ] - current_row

        if len(within_group_indices) > 0:
            chunks.append(row_group_table.take(pa.array(within_group_indices)))

        current_row += row_group_size

    if chunks:
        sampled_df = pa.concat_tables(chunks).to_pandas(use_threads=True)
    else:
        sampled_df = pd.DataFrame()

    buffer = io.StringIO()
    sampled_df.info(buf=buffer, memory_usage="deep", verbose=False)
    logger.debug("\n" + buffer.getvalue())
    logger.info("Data loaded successfully")

    if "sum_weights" in self.metadata:
        sum_weights = self.metadata["sum_weights"]
        if sum_weights > 0:
            sampled_df["weights"] = (sum_weights * sampled_df["weights"]) / sum(sampled_df["weights"])
        else:
            logger.warning("Sum of weights is zero. No balancing applied.")

    return sampled_df


# Monkeypatch: HiggsML.datasets.Data's private __load_data is name-mangled to
# _Data__load_data outside the class body.
_hml_datasets.Data._Data__load_data = _fast_load_data

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and process HiggsML data for analysis.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.pipeline.yaml",
        help="Configuration file path.",
    )
    return parser.parse_args()

def download_and_load(url: str, train_size: float) -> pd.DataFrame:
    """Download the dataset and return the training set as a DataFrame."""
    logger.info(f"Downloading dataset from {url}...")
    data = download_dataset(url)

    logger.info(f"Loading training set with size fraction: {train_size}")
    data.load_train_set(train_size=train_size)

    df = data.get_train_set()
    del data
    return df

def process_data(df: pd.DataFrame, list_of_processes: list, seed: int) -> pd.DataFrame:
    """
    Filter to the requested processes and balance by downsampling to the smallest class.
    """

    all_labels = df["detailed_labels"].unique()
    processes_to_exclude = list(set(all_labels) - set(list_of_processes))
    logger.info(f"Excluding processes: {processes_to_exclude}")

    df_filtered = df[~np.isin(df["detailed_labels"], processes_to_exclude)]

    counts = df_filtered["detailed_labels"].value_counts()
    logger.info(f"Counts before balancing:\n{counts}")

    # Downsample every process to the size of the smallest one,
    # rescaling weights so the total weight sum is preserved per process.
    min_process = counts.idxmin()
    n_min = counts.min()
    logger.info(f"Balancing to minimum process count ('{min_process}'): {n_min}")

    df_list = []
    for _, df_process in df_filtered.groupby("detailed_labels"):
        weight_sum_orig = df_process["weights"].sum() 
        df_sampled = df_process.sample(n=n_min, random_state=seed)
        df_sampled = df_sampled.copy()                  
        df_sampled["weights"] *= weight_sum_orig / df_sampled["weights"].sum()
        df_list.append(df_sampled)

    return pd.concat(df_list).reset_index(drop=True)


def apply_systematics(df: pd.DataFrame, syst_settings: dict) -> dict:
    """Generate the nominal dataset and all systematic variations."""
    dataset_dict = {}

    logger.info("Generating nominal dataset...")
    dataset_dict["nominal"] = systematics(data_set=df, dopostprocess=False)

    for sample_name, syst_args in syst_settings.items():
        logger.info(f"Generating systematic variation: {sample_name}")
        dataset_dict[sample_name] = systematics(data_set=df, dopostprocess=False, **syst_args)

    return dataset_dict


def save_root_files(
    dataset_dict: dict,
    output_dir: str,
    processes: list,
    selections: str,
) -> None:
    """
    Save each (sample, process) combination to its own ROOT file.
    """
    os.makedirs(output_dir, exist_ok=True)  
    logger.info(f"Output directory: {output_dir}")

    for sample, df in dataset_dict.items():
        output_path = os.path.join(output_dir, f"dataset_{sample}.root")
        logger.info(f"Writing {output_path}...")

        with uproot.recreate(output_path) as root_file:

            for process in processes:
                df_process = df[df["detailed_labels"] == process].copy()
                df_process = df_process.query(selections)

                # Drop the label column — not needed in the output tree
                columns_to_keep = [c for c in df_process.columns if c != "detailed_labels"]
                arrays = {col: df_process[col].to_numpy() for col in columns_to_keep}

                if arrays and len(df_process) > 0:
                    tree_name = f"tree_{process}"      
                    root_file[tree_name] = arrays
                    logger.info(f"  Wrote tree '{tree_name}' with {len(df_process)} events.")
                else:
                    logger.warning(
                        f"  No events for process '{process}' in sample '{sample}' "
                        f"after selection — tree not written."
                    )

def main() -> None:
    args = parse_args()
    config = load_config(args.config)["data_loader"]

    list_of_processes = config["data"]["processes"]
    selections = config["preprocess"]["selections"]
    seed = config["preprocess"]["seed"]

    # Inject the shared seed into each systematic's config
    syst_settings = config["systematics"]
    for syst_cfg in syst_settings.values():
        syst_cfg["seed"] = seed

    try:
        df_full = download_and_load(config["data"]["url"], config["data"]["train_size"])
        df_balanced = process_data(df_full, list_of_processes, seed)
        del df_full

        dataset_dict = apply_systematics(df_balanced, syst_settings)

        save_root_files(
            dataset_dict,
            config["output"]["dir"],
            list_of_processes,
            selections,
        )

        logger.info("Data loading workflow completed successfully.")

    except Exception as e:
        logger.error(f"Workflow failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()