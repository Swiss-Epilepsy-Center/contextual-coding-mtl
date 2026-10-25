import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import scipy.ndimage
from pathlib import Path
from typing import Tuple, List, Dict, Any

sys.path.insert(1, os.getcwd())

from utils.config import load_config
from utils.utils import apply_every_n_elements
from utils.frame_analysis import read_frames


def validate_paths(config: Dict[str, Any]) -> None:
    required_files = {
        "frames": Path(config["frames_path"]),
        "face_detection": Path(config["face_detection_path"]),
        "object_size": Path(config["object_size_path"]),
        "object_motion": Path(config["object_motion_path"]),
    }

    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(f"{name} not found at {path.resolve()}")


def get_trial_frame_indices(change_trial: pd.DataFrame) -> Tuple[List[int], List[int], np.ndarray]:
    clip_frame_ranges = np.array(change_trial[['trial_start_frame', 'trial_end_frame']])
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


def compute_object_size(coords: np.ndarray, image_shape: Tuple[int, int], frame_inds: List[int]) -> np.ndarray:
    areas = np.diff(coords[:, :, 0], axis=1) * np.diff(coords[:, :, 1], axis=1)
    normalized = (areas.ravel() / (image_shape[0] * image_shape[1])) * 100
    return np.array([normalized[i] for i in frame_inds])


def compute_face_sizes(detections: List[Any], image_shape: Tuple[int, int]) -> List[float]:
    sizes = []
    for det in detections:
        faces = det[0]
        if not faces:
            sizes.append(None)
            continue

        area = sum(
            (face["facial_area"][2] - face["facial_area"][0]) *
            (face["facial_area"][3] - face["facial_area"][1])
            for face in faces.values()
        )
        sizes.append(area / (image_shape[0] * image_shape[1]) * 100)

    return sizes


def insert_baseline(frames_dict: Dict[str, np.ndarray], face_mask: np.ndarray, frame_duration: int) -> None:
    insert_points = [0] + [
        i + 1 for i in range(len(face_mask) - 1)
        if (face_mask[i] != 0) != (face_mask[i + 1] != 0)
    ] + [len(face_mask)]

    baseline = slice(int(2100 / frame_duration) - 3, int(4100 / frame_duration) - 3)

    for key in frames_dict:
        values_to_insert = list(frames_dict[key][baseline])
        for j, ind in enumerate(insert_points):
            frames_dict[key] = np.insert(frames_dict[key], ind + j * len(values_to_insert), values_to_insert)


def save_pickle(data: Any, path: Path) -> None:
    with open(path, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved: {path}")


def main(config_path: Path) -> None:
    cfg = load_config(config_path)
    frame_cfg = cfg["frame_analysis"]
    sigma = cfg["events_sigma"]
    frame_duration = cfg["frame_duration"]
    bin_width = cfg["bin_width"]

    validate_paths(frame_cfg)

    save_root = Path(frame_cfg["save_root"])
    change_trial = pd.read_excel(frame_cfg["change_trial_path"]).dropna().astype(int)

    all_inds, face_inds, trial_ranges = get_trial_frame_indices(change_trial)
    frames = read_frames(frame_cfg["frames_path"], grayscale=False)
    image_shape = frames[0].shape[:2]
    frames = [frames[i] for i in all_inds]

    # Object Size
    print("Calculating object size...")
    obj_size_coords = np.load(frame_cfg["object_size_path"])
    obj_size = compute_object_size(obj_size_coords, image_shape, all_inds)

    # Face Size
    print("Calculating face sizes...")
    with open(frame_cfg["face_detection_path"], 'rb') as f:
        face_detections = pickle.load(f)
    face_sizes = compute_face_sizes(face_detections, image_shape)

    for i, idx in enumerate(face_inds):
        obj_size[idx] = face_sizes[i] if face_sizes[i] is not None else 0

    face_mask = np.zeros((np.sum(change_trial.trial_num_frames),))
    for i, idx in enumerate(face_inds):
        face_mask[idx] = face_sizes[i] if face_sizes[i] is not None else 0

    # Object Motion
    print("Calculating motion...")
    motion_coords = np.load(frame_cfg["object_motion_path"])
    motion = np.linalg.norm(np.diff(motion_coords, axis=0), axis=1)
    obj_motion = np.array([motion[i] for i in all_inds])
    obj_motion[trial_ranges[:, 1]] = 0  # Zero motion on last trial frame

    frames_data = {
        "obj_size": obj_size,
        "obj_movement": obj_motion,
    }

    if frame_cfg.get("insert_baseline", True):
        insert_baseline(frames_data, face_mask, frame_duration)

    # Save raw
    save_pickle(frames_data, save_root / f"frames_analysis_binwidth_{frame_duration}.pickle")

    # Smooth and save
    smooth_data = {k: scipy.ndimage.gaussian_filter1d(v, sigma) for k, v in frames_data.items()}
    save_pickle(smooth_data, save_root / f"smooth_frames_analysis_sigma_{sigma}_binwidth_{frame_duration}.pickle")

    # Categorize and save
    categ_data = {k: (v > np.mean(v)).astype(int) for k, v in smooth_data.items()}
    save_pickle(categ_data, save_root / f"categ_frames_analysis_sigma_{sigma}_binwidth_{frame_duration}.pickle")

    # Optional binning
    if bin_width and bin_width != frame_duration:
        for data in (frames_data, smooth_data, categ_data):
            for k in data:
                data[k] = apply_every_n_elements(data[k], bin_width // frame_duration, method="mean")

        save_pickle(frames_data, save_root / f"frames_analysis_binwidth_{bin_width}.pickle")
        save_pickle(smooth_data, save_root / f"smooth_frames_analysis_sigma_{sigma}_binwidth_{bin_width}.pickle")
        save_pickle(categ_data, save_root / f"categ_frames_analysis_sigma_{sigma}_binwidth_{bin_width}.pickle")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run frame analysis")
    parser.add_argument("-c", "--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
