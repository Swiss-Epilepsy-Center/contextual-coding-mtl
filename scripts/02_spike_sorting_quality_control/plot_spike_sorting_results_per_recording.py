import os
import sys
import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(1, os.getcwd())
from utils.config import load_config
from utils.utils import check_dir
from utils.data_handlers import Recordings


def plot_recording_raster(
        spikes, waveforms, el_names, 
        colors=['cornflowerblue', 'tomato', 'yellowgreen', 'orange', 'mediumorchid', 'lightblue'], 
        suptitle='', set_ylim=False
        ): 

    channels = np.unique(spikes[:, 0])

    fig, axes = plt.subplots(
                len(channels), 4, 
                sharex='col', width_ratios=[1, 1, 1, 4], 
                figsize=(22, len(channels)*3)
                ) 

    if len(channels) < 2: 
        axes = np.expand_dims(axes, 0)

    fig.suptitle(suptitle)

    for ch_i, ch in enumerate(channels): 

        ch_spikes = spikes[spikes[:, 0] == ch, :]

        ch_clusters = np.unique(ch_spikes[:, 2])

        ch_waveforms = waveforms[waveforms[:, 0] == ch, :]

        for cl_i, cl in enumerate(ch_clusters):

            cl_spikes = ch_spikes[ch_spikes[:, 2] == cl]
            cl_waveforms = ch_waveforms[ch_waveforms[:, 1] == cl]

            # isi
            isi = np.round(np.diff(cl_spikes[:, 1]))
            axes[ch_i, 0].hist(
                isi, 
                bins=range(100), 
                color=colors[cl_i], 
                edgecolor=colors[cl_i],
                alpha=.5, 
                label=f'Cl {cl_i+1}, {isi.shape[0]} spikes, {np.sum(isi < 3)}<3 ms'
            )
            
            axes[ch_i, 0].set_xlim(0, 100)

            # waveforms
            axes[ch_i, 1].plot(
                cl_waveforms[:, 2:].T, 
                color=colors[cl_i], 
                alpha=.1, 
                linewidth=.4, 
                label=f'Cluster {cl_i+1}', 
                )
            
            if set_ylim: 
                axes[ch_i, 1].set_ylim(-50, 100)

            # mean waveform 
            axes[ch_i, 2].plot(
                np.mean(cl_waveforms[:, 2:].T, axis=1), 
                color=colors[cl_i], 
                alpha=.5, 
                linewidth=2, 
                label=f'Cluster {cl_i+1}', 
                )


            # raster
            axes[ch_i, 3].plot(
                cl_spikes[:, 1], 
                cl_waveforms[:, 19], 
                '.', markersize=3, 
                color=colors[cl_i], 
                label=f'Cluster {cl_i+1}'
                )
            
            axes[ch_i, 2].set_title(f'Channel {el_names[ch_i]}')
            
        axes[ch_i, 0].legend()
        axes[ch_i, 2].legend()

    axes[ch_i, 0].set_xlabel('ISI (ms)')
    axes[ch_i, 1].set_xlabel('Time')
    axes[ch_i, 2].set_xlabel('Time')
    axes[ch_i, 3].set_xlabel('Time')

    plt.tight_layout()

    return fig


def main(config_path: Path, set_ylim: bool):
    config = load_config(config_path)
    data_root = Path(config["paths"]["su_data_path"]).resolve()
    save_root = Path(config["paths"]["raster_plot_savepath"]).resolve()

    check_dir(save_root)

    for folder in filter(lambda x: (data_root / x).is_dir(), os.listdir(data_root)):
        folder_path = data_root / folder

        if any("mat" in file for file in os.listdir(folder_path)):
            print(f"Plotting folder: {folder}")
            _, spikes, waveforms, _, _, el_names, _ = Recordings(data_root, [folder]).load_data("all")

            spikes = spikes[0].get_data()
            waveforms = waveforms[0]
            el_names = el_names[0]

            fig = plot_recording_raster(
                spikes, waveforms, el_names,
                suptitle=f"Recording {folder}\n\n",
                set_ylim=set_ylim
            )

            fig_path = save_root / f"spike_raster_{folder}.png"
            fig.savefig(fig_path)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize spike rasters for each recording.")
    parser.add_argument(
        "-c", "--config", type=Path, default=Path("config.yaml"),
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--ylim", action="store_true",
        help="Set common y-axis limit from -50 to 100 µV on waveform plots"
    )
    args = parser.parse_args()
    main(args.config, args.ylim)