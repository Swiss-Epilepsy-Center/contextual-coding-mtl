import os
import sys
import argparse
import numpy as np
import scipy.ndimage
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(1, os.getcwd())
from utils.config import load_config
from utils.data_handlers import read_patients_training_dataset, read_frame_analysis
from utils.analysis import process_neuron_shuffled, save_shuffled_LL_results
from utils.utils import check_dir

import warnings
warnings.filterwarnings('ignore')


def main(config_path):
    config = load_config(config_path)

    patients = config["patients"]
    data_root = config["paths"]["su_data_path"]
    save_root = config["paths"]["half_trial_model_selection_save_path"]
    frame_analysis_path = config["paths"]["video_segmentation"]
    events_sigma = config["events_sigma"]
    bin_width = config["bin_width"]
    signal_sigma = config["signal_simga"]
    n_shuffles = config["model_selection"]["n_shuffles"]
    n_folds = config["model_selection"]["n_folds_half_trial"]

    print(f"Starting half-trial shuffled pseudo-R². N folds: {n_folds}, N shuffles: {n_shuffles}, bin width: {bin_width}, signal smoothing sigma: {signal_sigma}, event smoothing sigma: {events_sigma}")

    X, Y, *_  = read_patients_training_dataset(patients, data_root, bin_width)

    if signal_sigma > 0:
        Y = scipy.ndimage.gaussian_filter1d(Y, signal_sigma, axis=0)

    frames_analysis, _ = read_frame_analysis(frame_analysis_path, events_sigma, bin_width, type="smooth")

    for trial_type in ["face", "landscape"]:

        trial_mask = X == (1 if trial_type == "face" else 0)
        trial_X = frames_analysis[:, trial_mask].T
        trial_Y = Y[trial_mask, :]

        result_flag = f"{trial_type}_shuffled_{n_shuffles}_folded_{n_folds}_sigma_{signal_sigma}"
        save_dir = os.path.join(save_root, result_flag)
        check_dir([save_root, save_dir])

        processed_files = os.listdir(save_dir)
        if len(processed_files) == 0:
            run_neurons = np.arange(Y.shape[1])
        else:
            processed_neurons = np.array([
                int(f.split("_")[1]) for f in processed_files if f.startswith("LLs_") and f.endswith(".json")
            ])
            all_neurons = np.arange(Y.shape[1])
            run_neurons = all_neurons[~np.in1d(all_neurons, processed_neurons)]

        print(f"Running model selection on {len(run_neurons)} neurons for '{trial_type}' trials...")

        with ProcessPoolExecutor(max_workers=48) as executor:
            futures = [
                executor.submit(
                    process_neuron_shuffled,
                    trial_X, trial_Y, neuron, n_shuffles,
                    max_flag=True, return_full=True, n_folds=n_folds
                )
                for neuron in run_neurons
            ]

            for future in tqdm(as_completed(futures), total=len(run_neurons)):
                n_neuron, LLfit, LLo, LLmax = future.result()
                neuron_savepath = os.path.join(save_dir, f"LLs_{n_neuron}_{result_flag}.json")
                save_shuffled_LL_results(LLfit, LLo, LLmax, neuron_savepath)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run half-trial shuffled pseudo R² model selection")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    args = parser.parse_args()
    main(args.config)
