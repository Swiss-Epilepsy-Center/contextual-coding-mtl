import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import scipy.ndimage
from pathlib import Path
from typing import Dict, Any, Tuple, List

sys.path.insert(1, os.getcwd())

from utils.config import load_config
from utils.utils import apply_every_n_elements
from utils.frame_analysis import read_frames


def get_trial_frame_indices(change_trial: pd.DataFrame) -> Tuple[List[int], List[int], np.ndarray]:
    clip_frame_ranges = np.array(change_trial[["trial_start_frame", "trial_end_frame"]])
    face_trial_indices = np.where(change_trial.type == 1)[0]

    face_start = change_trial.trial_num_frames.cumsum()[face_trial_indices]
    face_end = face_start + change_trial.trial_num_frames[face_trial_indices + 1].values - 1
    face_ranges = np.column_stack((face_start, face_end))

    face_inds = [i for s, e in face_ranges for i in range(s, e + 1)]
    all_inds = [i for s, e in clip_frame_ranges for i in range(s, e + 1)]

    trial_ranges = np.column_stack((
        [0] + change_trial.trial_num_frames.cumsum().tolist()[:-1],
        change_trial.trial_num_frames.cumsum() - 1,
        change_trial.type,
    ))

    return all_inds, face_inds, trial_ranges


def insert_baseline(frames_dict: Dict[str, np.ndarray], face_mask: np.ndarray, frame_duration: int) -> None:
    insert_points = [0] + [
        i + 1 for i in range(len(face_mask) - 1)
        if (face_mask[i] != 0) != (face_mask[i + 1] != 0)
    ] + [len(face_mask)]

    baseline = slice(int(2100 / frame_duration) - 3, int(4100 / frame_duration) - 3)

    for key in frames_dict:
        values_to_insert = list(frames_dict[key][baseline])
        for j, ind in enumerate(insert_points):
            frames_dict[key] = np.insert(
                frames_dict[key],
                ind + j * len(values_to_insert),
                values_to_insert,
            )


def save_pickle(data: Any, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved: {path}")


def crop_frame(frame: np.ndarray, y0: int, y1: int) -> np.ndarray:
    return frame[int(y0):int(y1) + 1, :, :]


def rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    frame = frame.astype(float)
    return (
        0.299 * frame[:, :, 0] +
        0.587 * frame[:, :, 1] +
        0.114 * frame[:, :, 2]
    )


def compute_luminance(frame: np.ndarray) -> float:
    return float(np.mean(rgb_to_gray(frame)))


def compute_contrast(frame: np.ndarray) -> float:
    return float(np.std(rgb_to_gray(frame)))


def compute_temperature(frame: np.ndarray) -> float:
    frame = frame.astype(float)
    R = frame[:, :, 0]
    G = frame[:, :, 1]
    B = frame[:, :, 2]
    return float(np.mean((R - B) / (R + G + B + 1e-6)))


def compute_raw_low_level_features(
    frames: List[np.ndarray],
    crop_y0: np.ndarray,
    crop_y1: np.ndarray,
) -> Dict[str, np.ndarray]:

    luminance = []
    contrast = []
    temperature = []

    for i, frame in enumerate(frames):
        frame_crop = crop_frame(frame, crop_y0[i], crop_y1[i])

        luminance.append(compute_luminance(frame_crop))
        contrast.append(compute_contrast(frame_crop))
        temperature.append(compute_temperature(frame_crop))

    return {
        "luminance": np.array(luminance),
        "contrast": np.array(contrast),
        "temperature": np.array(temperature),
    }


def main(config_path: Path) -> None:
    cfg = load_config(config_path)

    frame_cfg = cfg["frame_analysis"]
    sigma = cfg["events_sigma"]
    frame_duration = cfg["frame_duration"]
    bin_width = cfg["bin_width"]

    save_root = Path(frame_cfg["save_root"])
    save_root.mkdir(parents=True, exist_ok=True)

    boundary_crop_path = Path(
        frame_cfg.get(
            "boundary_crop_path",
            save_root / "blackbar_crop_metadata.pkl"
        )
    )

    print("Loading frames...")
    frames = read_frames(frame_cfg["frames_path"], grayscale=False)

    print("Loading black-bar crop metadata...")
    with open(boundary_crop_path, "rb") as f:
        boundary_crop = pickle.load(f)

    crop_y0 = boundary_crop["crop_y0"]
    crop_y1 = boundary_crop["crop_y1"]

    assert len(frames) == len(crop_y0) == len(crop_y1), (
        "Mismatch between number of raw frames and crop metadata."
    )

    print("Loading trial metadata...")
    change_trial = (
        pd.read_excel(frame_cfg["change_trial_path"])
        .dropna()
        .astype(int)
        .reset_index(drop=True)
    )

    all_inds, face_inds, trial_ranges = get_trial_frame_indices(change_trial)

    print("Computing raw-video low-level features...")
    raw_low_level = compute_raw_low_level_features(
        frames=frames,
        crop_y0=crop_y0,
        crop_y1=crop_y1,
    )

    print("Selecting experiment-presented frames...")
    low_level_data = {
        key: values[all_inds]
        for key, values in raw_low_level.items()
    }

    face_mask = np.zeros((np.sum(change_trial.trial_num_frames),))
    face_mask[face_inds] = 1

    if frame_cfg.get("insert_baseline", True):
        print("Inserting repeated landscape baseline...")
        insert_baseline(low_level_data, face_mask, frame_duration)

    save_pickle(
        low_level_data,
        save_root / f"low_level_features_binwidth_{frame_duration}.pickle",
    )

    print("Smoothing low-level features...")
    smooth_data = {
        k: scipy.ndimage.gaussian_filter1d(v, sigma)
        for k, v in low_level_data.items()
    }

    save_pickle(
        smooth_data,
        save_root / f"smooth_low_level_features_sigma_{sigma}_binwidth_{frame_duration}.pickle",
    )

    print("Categorizing low-level features...")
    categ_data = {
        k: (v > np.mean(v)).astype(int)
        for k, v in smooth_data.items()
    }

    save_pickle(
        categ_data,
        save_root / f"categ_low_level_features_sigma_{sigma}_binwidth_{frame_duration}.pickle",
    )

    if bin_width and bin_width != frame_duration:
        print(f"Binning from {frame_duration} ms to {bin_width} ms...")

        for data in (low_level_data, smooth_data, categ_data):
            for k in data:
                data[k] = apply_every_n_elements(
                    data[k],
                    bin_width // frame_duration,
                    method="mean",
                )

        save_pickle(
            low_level_data,
            save_root / f"low_level_features_binwidth_{bin_width}.pickle",
        )

        save_pickle(
            smooth_data,
            save_root / f"smooth_low_level_features_sigma_{sigma}_binwidth_{bin_width}.pickle",
        )

        save_pickle(
            categ_data,
            save_root / f"categ_low_level_features_sigma_{sigma}_binwidth_{bin_width}.pickle",
        )

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract low-level visual features")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    main(args.config)