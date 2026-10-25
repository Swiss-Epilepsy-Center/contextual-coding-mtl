import os
import sys
import argparse
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(1, os.getcwd())
from utils.config import load_config
from utils.utils import check_dir
from utils.data_handlers import read_patients_training_dataset


def plot_scores(isi, fr, snr, amp, save_path):
    f, axs = plt.subplots(1, 4, figsize=(20, 5))

    axs[0].hist(isi, bins=30, edgecolor='black')
    axs[0].set_xlabel('ISI <3 ms, %')
    axs[0].set_ylabel('Number of neurons')
    axs[0].set_title('Percentage of ISI <3 ms')

    axs[1].hist(fr, bins=30, edgecolor='black')
    axs[1].set_xlabel('Firing Rate (Hz)')
    axs[1].set_ylabel('Number of neurons')
    axs[1].set_title('Average Firing Rate')

    axs[2].hist(snr, bins=30, edgecolor='black')
    axs[2].set_xlabel('Signal-to-Noise Ratio (SNR)')
    axs[2].set_ylabel('Number of neurons')
    axs[2].set_title('SNR of Mean Waveform Peak')

    axs[3].hist(amp, bins=30, edgecolor='black')
    axs[3].set_xlabel('Mean Peak Amplitude (µV)')
    axs[3].set_ylabel('Number of neurons')
    axs[3].set_title('Peak Amplitude')

    f.tight_layout()
    f.savefig(os.path.join(save_path, 'cluster_scores.png'))
    plt.close(f)

    print(f'Saved figure to {os.path.join(save_path, 'cluster_scores.png')}')


def main(config_path: str):
    config = load_config(Path(config_path))
    patients = config["patients"]
    data_root = Path(config["paths"].get("su_data_path"))
    save_root = Path(config["paths"].get("clustering_scores_savepath"))
    check_dir(save_root)

    _, _, _, _, is_intervals, firing_rates, snr_values, peak_amplitudes, _, _ = read_patients_training_dataset(patients, data_root, 40)

    plot_scores(is_intervals, firing_rates, snr_values, peak_amplitudes, save_root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize clustering quality metrics')
    parser.add_argument('-config', type=str, default="config.yaml", help='Path to configuration file')
    args = parser.parse_args()
    main(args.config)