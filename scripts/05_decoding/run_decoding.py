import os 
import sys 
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(1, os.getcwd())
from utils.analysis import run_bootstrap_predictions


def main(args):

    X = np.load(args.x_path)
    Y = np.load(args.y_path)
    Y = np.log(Y + 1)

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    print("Running decoding on full dataset...")
    full_output_dir = output_path / "full"
    run_bootstrap_predictions(X, Y, 100, 'Bernoulli', args, full_output_dir)

    event_OS = np.load(args.os_path)
    event_MS = np.load(args.ms_path)

    mask_face = X == 1
    mask_land = X == 0

    for name, event_data in zip(["os", "ms"], [event_OS, event_MS]):
        for label, mask in zip(["f", "l"], [mask_face, mask_land]):
            print(f"Decoding {name.upper()} for {'face' if label == 'f' else 'landscape'} trials...")
            subset_output_dir = output_path / f"{name}_{label}"
            run_bootstrap_predictions(event_data[mask], Y[mask], 100, 'Gauss', args, subset_output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Decode events from population activity.")
    parser.add_argument("--x_path", type=str, required=True)
    parser.add_argument("--y_path", type=str, required=True)
    parser.add_argument("--os_path", type=str, required=True)
    parser.add_argument("--ms_path", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--n_jobs", type=int, default=-1)
    args = parser.parse_args()
    main(args)









