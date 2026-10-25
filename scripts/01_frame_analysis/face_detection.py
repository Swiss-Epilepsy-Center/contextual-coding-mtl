import os
import sys
import cv2
import pickle
import argparse
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from retinaface import RetinaFace
from typing import List, Dict, Any

sys.path.insert(1, os.getcwd())
from utils.config import load_config
from utils.frame_analysis import get_sorted_frame_paths


def load_face_frame_indices(change_trial_path: Path) -> List[int]:
    """
    Load frame indices for face trials from Excel file.

    Args:
        change_trial_path: Path to Excel file with frame ranges.

    Returns:
        List of frame indices corresponding to face trials.
    """
    change_trial = pd.read_excel(change_trial_path).dropna().astype(int)
    face_ranges = change_trial.loc[change_trial['type'] == 1, ['trial_start_frame', 'trial_end_frame']].values

    face_inds = []
    for start, end in face_ranges:
        face_inds.extend(range(start, end + 1))

    return face_inds


def detect_faces_in_image(image_path: Path, threshold: float) -> Dict[str, Any]:
    """
    Detect faces in a single image.

    Args:
        image_path: Path to the image file.
        threshold: Detection confidence threshold.

    Returns:
        Dictionary of detected faces.
    """
    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    return RetinaFace.detect_faces(image, threshold=threshold)


def run_retinaface_detection(
    frames_dir: Path,
    change_trial_path: Path,
    threshold: float,
    save_path: Path,
    read_path: Path,
    rerun: bool = False
) -> None:
    """
    Run face detection on a set of frames using RetinaFace.

    Args:
        frames_dir: Directory containing PNG frames.
        change_trial_path: Excel file with trial frame ranges.
        threshold: Detection threshold for RetinaFace.
        save_path: Path to save detection results.
        read_path: Path to read previous detection results.
        rerun: Whether to rerun detection only for missing frames.
    """
    image_files = get_sorted_frame_paths(frames_dir)
    face_inds = load_face_frame_indices(change_trial_path)

    print(face_inds)

    if read_path.exists():
        with open(read_path, 'rb') as f:
            all_detected_faces = pickle.load(f)
    else:
        all_detected_faces = []

    if rerun:
        print("Running detection from scratch...")
        start_idx = len(all_detected_faces)

        for i in tqdm(range(start_idx, len(face_inds)), desc='Detecting faces'):
            frame_idx = face_inds[i]
            detected_faces = detect_faces_in_image(image_files[frame_idx], threshold)
            all_detected_faces.append([detected_faces])

            with open(save_path, 'wb') as f:
                pickle.dump(all_detected_faces, f)

    else:
        print("Re-running detection only on frames with missing detections...")
        for i, detected in enumerate(all_detected_faces):
            if len(detected[0]) == 0:
                frame_idx = face_inds[i]
                new_faces = detect_faces_in_image(image_files[frame_idx], threshold)
                all_detected_faces[i] = [new_faces]

                with open(save_path, 'wb') as f:
                    pickle.dump(all_detected_faces, f)

                print(f"Re-detected frame {frame_idx}")


def main(config_path: Path) -> None:
    """
    Load config and run RetinaFace detection based on specified settings.

    Args:
        config_path: Path to the configuration file.
    """
    config = load_config(config_path)
    frame_cfg = config['frame_analysis']
    retina_cfg = frame_cfg['retina_face_detection']

    run_retinaface_detection(
        frames_dir=Path(frame_cfg['frames_path']),
        change_trial_path=Path(frame_cfg['change_trial_path']),
        threshold=retina_cfg.get('detection_threshold', 0.9),
        save_path=Path(retina_cfg['save_path']),
        read_path=Path(retina_cfg['read_path']),
        rerun=retina_cfg.get('rerun', False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RetinaFace detection on video frames using config.")
    parser.add_argument(
        "-c", "--config", type=Path, default=Path("config.yaml"),
        help="Path to YAML configuration file"
    )
    args = parser.parse_args()
    main(args.config)