import os
from pathlib import Path
from typing import Callable, List, Tuple, Union, Dict
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
from natsort import natsorted

Frame = np.ndarray 


def get_crop_coords(video_path: Union[str, Path]) -> Tuple[List[int], List[int]]:
    """
    Estimate cropping coordinates (x, y) from intensity differences in the first frame.

    Args:
        video_path: Path to a video file.

    Returns:
        Tuple containing x and y crop coordinates: ([x_start, x_end], [y_start, y_end])
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {video_path}")

    frames: List[Frame] = [cap.read()[1] for _ in range(2)]
    cap.release()

    if frames[1] is None:
        raise ValueError("Could not read frames from the video.")

    x_intensity = np.mean(frames[1], axis=0)[:, 0]
    y_intensity = np.mean(frames[1], axis=1)[:, 0]

    x = [int(np.argmax(np.diff(x_intensity))), int(np.argmin(np.diff(x_intensity)))]
    y = [int(np.argmax(np.diff(y_intensity))), int(np.argmin(np.diff(y_intensity)))]

    return x, y


def read_avi(video_path: Union[str, Path], crop_x: List[int], crop_y: List[int]) -> List[Frame]:
    """
    Read and crop video frames.

    Args:
        video_path: Path to a video file.
        crop_x: Cropping range along x-axis (start, end).
        crop_y: Cropping range along y-axis (start, end).

    Returns:
        List of cropped RGB frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {video_path}")

    frames: List[Frame] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cropped = frame[crop_y[0]:crop_y[1], crop_x[0]:crop_x[1], :]
        frames.append(cropped)

    cap.release()
    return frames


def write_frames(
    frames: List[Frame],
    save_dir: Union[str, Path],
    transform_func: Callable[[Frame], Frame] = lambda x: x,
    grayscale: bool = False
) -> None:
    """
    Save transformed frames as PNG images.

    Args:
        frames: List of image frames.
        save_dir: Output directory.
        transform_func: Function applied to each frame.
        grayscale: Whether to apply grayscale colormap.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    for i, frame in tqdm(enumerate(frames), total=len(frames), desc="Saving frames"):
        file_path = save_path / f"frame_{i}.png"
        image = transform_func(frame)
        cmap = 'viridis' if grayscale else None
        plt.imsave(file_path, image, cmap=cmap)


def get_sorted_frame_paths(frames_dir: Path) -> List[Path]:
    """
    Retrieve and sort PNG image paths from a directory.

    Args:
        frames_dir: Directory containing .png frames.

    Returns:
        Sorted list of image paths.
    """
    return natsorted([f for f in frames_dir.glob("*.png")])


def read_frames(save_dir: Union[str, Path], grayscale: bool = False) -> List[Frame]:
    """
    Load PNG frames from a directory.

    Args:
        save_dir: Folder containing frame images.
        grayscale: If True, loads images in grayscale.

    Returns:
        List of frames as numpy arrays.
    """
    
    image_files = get_sorted_frame_paths(Path(save_dir))
    frames: List[Frame] = []

    for img_file in tqdm(image_files, desc="Reading frames"):
        img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_file}")
        if not grayscale:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(img)

    return frames


def trim_detection(
    detected_faces: Dict[int, List[Dict[str, Dict[str, Union[float, int]]]]],
    trials: List[int],
    face_trial_ranges: Dict[int, Tuple[int, int]],
    threshold: float
) -> Dict[int, List[Dict[str, Dict[str, Union[float, int]]]]]:
    """
    Trim face detections by filtering on confidence score.

    Args:
        detected_faces: Detection results by frame index.
        trials: List of trial indices.
        face_trial_ranges: Dict of trial index to (start_frame, end_frame).
        threshold: Minimum confidence score for a detection.

    Returns:
        Filtered detection results.
    """
    for trial in trials:
        start_idx, end_idx = face_trial_ranges.get(trial, (None, None))
        if start_idx is None or end_idx is None:
            continue

        for ind in range(start_idx, end_idx + 1):
            frame_faces = detected_faces.get(ind, [{}])[0]
            filtered = {
                key: {**val, 'score': 1}
                for key, val in frame_faces.items()
                if val.get('score', 0) > threshold
            }
            detected_faces[ind][0] = filtered

    return detected_faces