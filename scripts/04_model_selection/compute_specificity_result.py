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
    rsquare_significance_neuron
)
from utils.utils import check_dir


def main(config_path):
    config = load_config(config_path)

    model_selection_path = config["paths"]["model_selection_save_path"]
    n_folds = config["model_selection"]["n_folds"]
    n_shuffles = config["model_selection"]["n_shuffles"]
    signal_sigma = config["signal_simga"]
    method = config["model_selection"]["model_selection_method"]
    percentile = config["model_selection"]["model_selection_prcentile"]

    LLfit, LLo, LLmax = read_rsq(model_selection_path, type_flag="folded", n=n_folds, sigma=signal_sigma)
    _, fR_full = get_rsq_folded(LLfit, LLo, LLmax)

    result_flag = f"shuffled_{n_shuffles}_folded_{n_folds}_sigma_{signal_sigma}"
    save_folder = os.path.join(model_selection_path, result_flag)
    check_dir(save_folder)

    files = get_sorted_files(save_folder)

    specificity_pvals = []
    for neuron in tqdm(range(fR_full.shape[0]), desc="Computing specificity p-values"):
        LLfit, LLo, LLmax = read_lls_neuron(save_folder, files, neuron)
        _, sR_full = get_rsq_shuffled(LLfit, LLo, LLmax)

        real_rsq = fR_full[neuron]
        shuffled_median = np.nanmedian(sR_full, axis=2)

        neuron_pvals = rsquare_significance_neuron(
            real_rsq, shuffled_median, method=method, prcentile=percentile
        )
        specificity_pvals.append(neuron_pvals)

    specificity_pvals = np.array(specificity_pvals)

    out_path = os.path.join(model_selection_path, f"specificity_shuffled_{n_shuffles}_folded_{n_folds}_sigma_{signal_sigma}.npy")
    np.save(out_path, specificity_pvals)

    print(f"\nSpecificity p-values saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute specificity p-values for model selection")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    args = parser.parse_args()
    main(args.config)