import os
import sys
import cv2
import argparse
from pathlib import Path

sys.path.insert(1, os.getcwd())
from utils.config import load_config
import utils.frame_analysis as frame_analysis


def extract_and_save_frames(video_path: Path, frames_dir: Path, overwrite: bool = False) -> None:
    """
    Extract frames from a video, crop them, and save them to a directory.

    Args:
        video_path: Path to the input video file.
        frames_dir: Path where cropped frames should be saved.
        overwrite: Whether to overwrite existing frames.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path.resolve()}")

    if frames_dir.exists() and not overwrite:
        print(f"Frames already exist in {frames_dir}. Skipping extraction.")
        return

    print("Cropping frames...")

    crop_x, crop_y = frame_analysis.get_crop_coords(str(video_path))
    frames = frame_analysis.read_avi(str(video_path), crop_x, crop_y)

    print(f"Saving cropped frames in: {frames_dir}")
    frame_analysis.write_frames(
        frames,
        frames_dir,
        transform_func=lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    )

    del frames


def main(config_path: Path) -> None:
    """
    Load configuration and initiate frame extraction.

    Args:
        config_path (Path): Path to the YAML configuration file.
    """
    config = load_config(config_path)
    frame_cfg = config.get("frame_analysis", {})

    video_path = Path(frame_cfg["video_path"])
    frames_dir = Path(frame_cfg["frames_path"])
    overwrite = frame_cfg.get("overwrite", False)

    extract_and_save_frames(video_path, frames_dir, overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract and crop frames from video.")
    parser.add_argument(
        "-c", "--config", type=Path, default=Path("config.yaml"),
        help="Path to the YAML configuration file."
    )

    args = parser.parse_args()
    main(args.config)










