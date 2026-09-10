"""Direct adaptation of FAIR_universe_Higgs_tautau/scripts/data_nn_eval.py:
evaluates the trained nominal + systematic (nu Up/Dn) density-ratio models
for "pos"/"neg" on the Asimov (merged nominal SR) dataset, aggregates
ensemble members, and writes ratio_pos.npy/ratio_neg.npy + asimov_weights.npy
-- exactly the paths config_fit_nsbi.yml's Regions[SR].TrainedModels point
to. Fully generic (no Higgs-specific logic besides branch/print cleanup).
"""

import os
from pathlib import Path
import argparse
import warnings
import logging
import numpy as np
import yaml
import mplhep as hep
import pickle

import nsbi_common_utils

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

hep.style.use(hep.style.ATLAS)


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained density-ratio ensembles on the Asimov dataset")
    parser.add_argument('--config', type=str, default='config.pipeline.yaml',
                         help='Path to the YAML configuration file')
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("Starting neural network evaluation.")

    config_workflow_nominal = load_config(args.config)["neural_likelihood_ratio_estimation"]
    config_workflow_systematics = load_config(args.config)["systematic_uncertainty"]

    nsbi_fit_config_path = config_workflow_nominal["nsbi_fit_config"]
    fit_config_nsbi = nsbi_common_utils.configuration.ConfigManager(file_path_string=nsbi_fit_config_path)

    features, features_scaling = fit_config_nsbi.get_training_features()
    logger.info(f"Training features loaded: {len(features)} features")

    branches_to_load = features   # no region-splitter branch needed -- single SR region

    datasets_helper = nsbi_common_utils.datasets.datasets(
        config_path=nsbi_fit_config_path,
        branches_to_load=branches_to_load
    )

    logger.info("Loading datasets from paths defined in fit config...")
    dataset_incl_dict = datasets_helper.load_datasets_from_config(load_systematics=False)
    dataset_incl_nominal = dataset_incl_dict["Nominal"].copy()

    region = config_workflow_nominal["filter_region"]
    dataset_SR_nominal = datasets_helper.filter_region_dataset(dataset_incl_nominal, region=region)

    basis_processes = fit_config_nsbi.get_basis_samples()
    logger.info(f"Basis processes: {basis_processes}")

    logger.info("Merging dataframes for final evaluation.")
    dataset_Asimov_SR = datasets_helper.merge_dataframe_dict_for_training(
        dataset_SR_nominal, None, samples_to_merge=basis_processes
    )

    weight_save_path = fit_config_nsbi.get_channel_asimov_weight_path(channel_name=region)
    np.save(weight_save_path, dataset_Asimov_SR.weights.to_numpy())

    path_to_saved_data = config_workflow_nominal["saved_data_path"]
    if not path_to_saved_data.endswith('/'):
        path_to_saved_data += '/'

    training_input_dir_name = config_workflow_nominal["output_training_dir"]
    trained_models_path = os.path.join(path_to_saved_data, training_input_dir_name)
    if not trained_models_path.endswith('/'):
        trained_models_path += '/'

    ensemble_members = config_workflow_nominal.get("num_ensemble_members_evaluation", 1)
    aggregation_type = config_workflow_nominal.get("ensemble_aggregation_type", "mean_ratio")

    logger.info("Evaluating and saving nominal density ratios on Asimov dataset")
    for process_type in basis_processes:

        path_to_saving_evaluated_ratios = os.path.join(trained_models_path, f'output_ratios_{process_type}/')

        score_pred = np.ones((ensemble_members, dataset_Asimov_SR.shape[0]))
        ratio_pred = np.ones((ensemble_members, dataset_Asimov_SR.shape[0]))
        loaded_indices = []

        for ensemble_index in range(ensemble_members):
            ensemble_index_label = '' if ensemble_members == 1 else str(ensemble_index)
            path_to_trained_models = os.path.join(trained_models_path, f'output_model_params_{process_type}{ensemble_index_label}/')

            path_to_saved_scaler = f"{path_to_trained_models}model_scaler{ensemble_index_label}.bin"
            path_to_saved_model = f"{path_to_trained_models}model{ensemble_index_label}.onnx"

            model_file = Path(path_to_saved_model)
            if not model_file.is_file():
                logger.warning(f"No model exists for ensemble index {ensemble_index} for process {process_type}")
                continue

            scaler, model_NN = nsbi_common_utils.training.load_trained_model(path_to_saved_model, path_to_saved_scaler)
            score_pred[ensemble_index] = nsbi_common_utils.training.predict_with_model(dataset_Asimov_SR[features], scaler, model_NN)
            ratio_pred[ensemble_index] = nsbi_common_utils.training.convert_score_to_ratio(score_pred[ensemble_index])
            loaded_indices.append(ensemble_index)

        if not loaded_indices:
            logger.error(f"No ensemble members loaded for process {process_type}, skipping (no ratio file written)")
            continue

        if aggregation_type == 'median_ratio':
            ratio_ensemble = np.median(ratio_pred[loaded_indices], axis=0)
        elif aggregation_type == 'mean_ratio':
            ratio_ensemble = np.mean(ratio_pred[loaded_indices], axis=0)
        elif aggregation_type == 'median_score':
            score_aggregate = np.median(score_pred[loaded_indices], axis=0)
            ratio_ensemble = score_aggregate / (1.0 - score_aggregate)
        elif aggregation_type == 'mean_score':
            score_aggregate = np.mean(score_pred[loaded_indices], axis=0)
            ratio_ensemble = score_aggregate / (1.0 - score_aggregate)
        else:
            raise Exception("aggregation_type not recognized, please choose between median_ratio, mean_ratio, median_score or mean_score")

        saved_ratio_path = f"{path_to_saving_evaluated_ratios}ratio_{process_type}.npy"
        os.makedirs(path_to_saving_evaluated_ratios, exist_ok=True)
        np.save(saved_ratio_path, ratio_ensemble)

        logger.info(f"Nominal density ratios for {process_type} basis point saved to: {saved_ratio_path}")

    logger.info("All nominal ratios evaluated on Asimov and saved.")

    logger.info("Running evaluation on Asimov with systematic variation networks...")

    training_input_dir_name = config_workflow_systematics["output_training_dir"]
    trained_models_path = os.path.join(path_to_saved_data, training_input_dir_name)
    if not trained_models_path.endswith('/'):
        trained_models_path += '/'

    calibration_flag = config_workflow_systematics["training_settings"].get("calibration", False)
    syst_ensemble_members = config_workflow_systematics.get("num_ensemble_members_evaluation", 1)
    syst_aggregation_type = config_workflow_systematics.get("ensemble_aggregation_type", "mean_ratio")

    for process_type in basis_processes:
        for dict_syst in fit_config_nsbi.config["Systematics"]:
            if (process_type not in dict_syst["Samples"]) or (dict_syst["Type"] != "NormPlusShape"):
                continue

            syst = dict_syst["Name"]

            for direction in ["Up", "Dn"]:
                output_name_base = f'{process_type}_{syst}_{direction}'
                path_to_saving_evaluated_ratios = os.path.join(trained_models_path, f'output_ratios_{output_name_base}/')

                score_pred_all = np.ones((syst_ensemble_members, dataset_Asimov_SR.shape[0]))
                ratio_pred_all = np.ones((syst_ensemble_members, dataset_Asimov_SR.shape[0]))
                loaded_indices = []

                for ensemble_index in range(syst_ensemble_members):
                    ensemble_index_label = '' if syst_ensemble_members == 1 else str(ensemble_index)

                    output_name = f'{output_name_base}{ensemble_index_label}'
                    path_to_trained_models = os.path.join(trained_models_path, f'output_model_params_{output_name}/')

                    path_to_saved_scaler = f"{path_to_trained_models}model_scaler{ensemble_index_label}.bin"
                    path_to_saved_model = f"{path_to_trained_models}model{ensemble_index_label}.onnx"

                    model_file = Path(path_to_saved_model)
                    if not model_file.is_file():
                        logger.warning(f"No model exists for ensemble index {ensemble_index} for {output_name_base}")
                        continue

                    scaler, model_NN = nsbi_common_utils.training.load_trained_model(path_to_saved_model, path_to_saved_scaler)

                    calibration_model = None
                    if calibration_flag:
                        path_to_calibrator_model = f"{path_to_trained_models}model_calibrated_hist{ensemble_index_label}.obj"
                        if not os.path.exists(path_to_calibrator_model):
                            logger.warning(f"No calibration model found with name {path_to_calibrator_model}")
                        else:
                            with open(path_to_calibrator_model, 'rb') as file_calibration:
                                calibration_model = pickle.load(file_calibration)

                    score_pred_all[ensemble_index] = nsbi_common_utils.training.predict_with_model(
                        dataset_Asimov_SR[features], scaler, model_NN, calibration_model=calibration_model)
                    ratio_pred_all[ensemble_index] = nsbi_common_utils.training.convert_score_to_ratio(score_pred_all[ensemble_index])
                    loaded_indices.append(ensemble_index)

                if not loaded_indices:
                    logger.error(f"No ensemble members loaded for {output_name_base}, skipping")
                    continue

                if syst_aggregation_type == 'median_ratio':
                    ratio_ensemble = np.median(ratio_pred_all[loaded_indices], axis=0)
                elif syst_aggregation_type == 'mean_ratio':
                    ratio_ensemble = np.mean(ratio_pred_all[loaded_indices], axis=0)
                elif syst_aggregation_type == 'median_score':
                    score_aggregate = np.median(score_pred_all[loaded_indices], axis=0)
                    ratio_ensemble = score_aggregate / (1.0 - score_aggregate)
                elif syst_aggregation_type == 'mean_score':
                    score_aggregate = np.mean(score_pred_all[loaded_indices], axis=0)
                    ratio_ensemble = score_aggregate / (1.0 - score_aggregate)
                else:
                    raise ValueError(f"Unknown aggregation_type: {syst_aggregation_type}")

                saved_ratio_path = f"{path_to_saving_evaluated_ratios}ratio_{process_type}.npy"
                os.makedirs(path_to_saving_evaluated_ratios, exist_ok=True)
                np.save(saved_ratio_path, ratio_ensemble)

                logger.info(f"Systematic density ratios for {syst}_{direction} ({len(loaded_indices)} ensemble members) "
                            f"affecting {process_type} saved to: {saved_ratio_path}")

    logger.info("All systematic density ratios evaluated on Asimov and saved.")


if __name__ == "__main__":
    main()
