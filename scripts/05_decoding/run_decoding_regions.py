import os
import sys
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(1, os.getcwd())
from utils.analysis import run_bootstrap_predictions_by_region


def main(args):
    X_condition = np.load(args.x_path) 
    Y = np.load(args.y_path)
    Y = np.log(Y + 1)
    regions = np.load(args.regions_path)
    event_OS = np.load(args.os_path)
    event_MS = np.load(args.ms_path)

    mask_face = X_condition == 1
    mask_land = X_condition == 0

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    condition_specs = [
        ("fl", X_condition, Y),
        ("os_f", event_OS[mask_face], Y[mask_face]),
        ("os_l", event_OS[mask_land], Y[mask_land]),
        ("ms_f", event_MS[mask_face], Y[mask_face]),
        ("ms_l", event_MS[mask_land], Y[mask_land]),
    ]

    for label, X_target, Y_subset in condition_specs:
        print(f"Running region-wise decoding for condition: {label}")
        out_dir = output_path / label
        run_bootstrap_predictions_by_region(X_target, Y_subset, regions[:Y_subset.shape[1]], 100, 'Gauss', args, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Region-based decoding by condition.")
    parser.add_argument("--x_path", type=str, required=True)
    parser.add_argument("--y_path", type=str, required=True)
    parser.add_argument("--regions_path", type=str, required=True)
    parser.add_argument("--os_path", type=str, required=True)
    parser.add_argument("--ms_path", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--n_jobs", type=int, default=-1)
    args = parser.parse_args()
    main(args)
