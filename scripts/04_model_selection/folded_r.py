import os
import sys
import json
import argparse
import numpy as np
import scipy.ndimage
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings

sys.path.insert(1, os.getcwd())
from utils.config import load_config
from utils.data_handlers import read_patients_training_dataset, read_frame_analysis
from utils.analysis import process_neuron_folded, save_LL_results
from utils.utils import check_dir

warnings.filterwarnings('ignore')


def main(config_path):
    config = load_config(config_path)

    patients = config["patients"]
    data_root = config["paths"]["su_data_path"]
    save_root = config["paths"]["model_selection_save_path"]
    frame_analysis_path = config["paths"]["video_segmentation"]
    events_sigma = config["events_sigma"]
    bin_width = config["bin_width"]
    signal_sigma = config["signal_simga"]
    n_folds = config["model_selection"]["n_folds"]

    print(f"Starting folded pseudo-R². N folds: {n_folds}, bin width: {bin_width}, signal smoothing sigma: {signal_sigma}, events smoothing sigma: {events_sigma}")

    X, Y, *_  = read_patients_training_dataset(patients, data_root, bin_width)
    frames_analysis, _ = read_frame_analysis(frame_analysis_path, events_sigma, bin_width, type='smooth')
    full_X = np.vstack((X, frames_analysis)).T

    if signal_sigma > 0:
        Y = scipy.ndimage.gaussian_filter1d(Y, signal_sigma, axis=0)

    check_dir(save_root)

    result_flag = 'folded'
    LLFit_path = os.path.join(save_root, f'LLfit_{result_flag}_{n_folds}_{signal_sigma}.json')
    LLo_path = os.path.join(save_root, f'LLo_{result_flag}_{n_folds}_{signal_sigma}.json')
    LLmax_path = os.path.join(save_root, f'LLmax_{result_flag}_{n_folds}_{signal_sigma}.json')

    if os.path.exists(LLFit_path): 

        with open(LLFit_path, 'r') as outfile: 
            LL_fit = json.load(outfile)

        processed_neurons = np.array(list(LL_fit.keys())).astype(int)
        all_neurons = np.array(range(Y.shape[1]))
        run_neurons = all_neurons[~np.in1d(all_neurons, processed_neurons)]

    else: 
        run_neurons = np.array(range(Y.shape[1]))


    print(f"Running model selection on {len(run_neurons)} neurons...")


    with ProcessPoolExecutor(max_workers=48) as executor:
        
        futures = [
            executor.submit(process_neuron_folded, full_X, Y, n_neuron, n_folds) 
            for n_neuron in tqdm(run_neurons)
        ]

        for future in tqdm(as_completed(futures), total=len(run_neurons)):
            
            print(future)
            print(future.result())

            n_neuron, LLfit, LLo, LLmax = future.result()
            save_LL_results(n_neuron, LLfit, LLo, LLmax, LLFit_path, LLo_path, LLmax_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run folded pseudo R² model selection")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    args = parser.parse_args()
    main(args.config)

