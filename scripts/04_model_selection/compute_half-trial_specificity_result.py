import os
import sys
import argparse
import numpy as np
from tqdm import tqdm

sys.path.insert(1, os.getcwd())

from utils.config import load_config
from utils.analysis import (
    read_rsq,
    get_rsq_folded,
    get_sorted_files,
    read_lls_neuron,
    get_rsq_shuffled,
    rsquare_significance_neuron,
)
from utils.utils import check_dir


def main(config_path):
    config = load_config(config_path)

    model_selection_path = config["paths"]["half_trial_model_selection_save_path"]
    n_folds = config["model_selection"]["n_folds_half_trial"]
    n_shuffles = config["model_selection"]["n_shuffles"]
    signal_sigma = config["signal_simga"]
    method = config["model_selection"]["model_selection_method"]
    percentile = config["model_selection"]["model_selection_prcentile"]

    check_dir(model_selection_path)

    half_trials_pvals = {}

    for trial_type in ["face", "landscape"]:
        print(f"\nProcessing {trial_type} trials...")

        LLfit, LLo, LLmax = read_rsq(
            model_selection_path,
            type_flag=f"{trial_type}_folded",
            n=n_folds,
            sigma=signal_sigma,
        )
        _, fR_full = get_rsq_folded(LLfit, LLo, LLmax)

        result_flag = f"{trial_type}_shuffled_{n_shuffles}_folded_{n_folds}_sigma_{signal_sigma}"
        savefolder = os.path.join(model_selection_path, result_flag)
        files = get_sorted_files(savefolder)

        trial_pvals = []
        for neuron in tqdm(range(fR_full.shape[0]), desc=f"{trial_type} neurons"):
            LLfit, LLo, LLmax = read_lls_neuron(savefolder, files, neuron)
            _, sR_full = get_rsq_shuffled(LLfit, LLo, LLmax)

            line_d = fR_full[neuron]
            hist_d = np.nanmedian(sR_full, axis=2)

            pvals = rsquare_significance_neuron(
                line_d, hist_d, method=method, prcentile=percentile
            )
            trial_pvals.append(pvals)

        half_trials_pvals[trial_type] = np.array(trial_pvals)


    save_path = os.path.join(
        model_selection_path,
        f"specificity_half_trials_shuffled_{n_shuffles}_folded_{n_folds}_sigma_{signal_sigma}.npy",
    )
    np.save(save_path, half_trials_pvals)
    print(f"\nHalf-trial specificity p-values saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute half-trial specificity p-values")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    args = parser.parse_args()
    main(args.config)
