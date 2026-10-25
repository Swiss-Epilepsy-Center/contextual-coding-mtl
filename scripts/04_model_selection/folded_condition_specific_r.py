import os
import sys
import json
import pickle
import argparse
import warnings

import numpy as np
import scipy.ndimage

from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from sklearn.model_selection import KFold
from statsmodels.discrete.count_model import ZeroInflatedPoisson

sys.path.insert(1, os.getcwd())

from utils.config import load_config
from utils.data_handlers import read_patients_training_dataset, read_frame_analysis
from utils.utils import check_dir

warnings.filterwarnings("ignore")


# ============================================================
# Helpers
# ============================================================

def add_intercept(X):
    return np.column_stack([np.ones(X.shape[0]), X])


def cut_nans(signal, events):
    """
    Match the existing utility logic:
    remove timepoints where the neural response is NaN.
    """
    inds = ~np.isnan(signal)
    return signal[inds], events[inds, :]


def get_zip_llh(y, x, params):
    """
    Compute ZIP log-likelihood for already fitted parameters.
    """
    return ZeroInflatedPoisson(y, x).loglike(params)


def safe_json_load(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_LL_results(n_neuron, LLfit, LLo, LLmax, LLFit_path, LLo_path, LLmax_path):
    """
    Same storage logic as the original model-selection scripts:
    one JSON dictionary per LL type, keyed by neuron index.
    """
    LL_fit = safe_json_load(LLFit_path)
    LL_o = safe_json_load(LLo_path)
    LL_max = safe_json_load(LLmax_path)

    LL_fit[str(n_neuron)] = LLfit
    LL_o[str(n_neuron)] = LLo
    LL_max[str(n_neuron)] = LLmax

    with open(LLFit_path, "w") as f:
        json.dump(LL_fit, f)

    with open(LLo_path, "w") as f:
        json.dump(LL_o, f)

    with open(LLmax_path, "w") as f:
        json.dump(LL_max, f)


def save_weight_results(n_neuron, fold_weights, weights_path):
    """
    Save fold-wise coefficients for one neuron.

    Output format:
    {
        "0": [
            {"fold": 0, "inflation": ..., "intercept": ..., "FL": ..., ...},
            {"fold": 1, "inflation": ..., "intercept": ..., "FL": ..., ...},
            ...
        ],
        ...
    }
    """
    weights = safe_json_load(weights_path)
    weights[str(n_neuron)] = fold_weights

    with open(weights_path, "w") as f:
        json.dump(weights, f)


def fit_zip_model(X_train, y_train):
    """
    Fit ZIP model.

    X_train should already include the intercept.
    """
    model = ZeroInflatedPoisson(y_train, X_train)
    result = model.fit(disp=0)
    return result.params


def fit_and_score_fold(
    X_train,
    y_train,
    X_test,
    y_test,
):
    """
    Fit fixed ZIP model on train set and evaluate LL on test set.
    Returns test LL and fitted params.
    """
    params = fit_zip_model(X_train, y_train)
    ll_test = get_zip_llh(y_test, X_test, params)

    return ll_test, params


def fixed_model_folded_zip(
    X,
    y,
    feature_names,
    n_folds,
):
    """
    Fixed-model folded ZIP evaluation.

    Returns:
        LL_fit: list of test log-likelihoods for fixed model
        LL_o: list of test log-likelihoods for intercept-only null
        LL_max: list of approximate upper-bound log-likelihoods
        fold_weights: list of coefficient dictionaries per fold
    """
    y_cut, X_cut = cut_nans(y.copy(), X.copy())

    X_full = add_intercept(X_cut)

    kf = KFold(n_splits=n_folds)

    LL_fit = np.full(n_folds, np.nan)
    LL_o = np.full(n_folds, np.nan)
    LL_max = np.full(n_folds, np.nan)

    param_names = ["inflation", "intercept"] + list(feature_names)
    fold_weights = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X_full)):
        try:
            # ----------------------------------------------------
            # Fixed model
            # ----------------------------------------------------
            ll_fit, params = fit_and_score_fold(
                X_train=X_full[train_idx],
                y_train=y_cut[train_idx],
                X_test=X_full[test_idx],
                y_test=y_cut[test_idx],
            )

            LL_fit[fold_idx] = ll_fit

            if len(params) == len(param_names):
                fold_weights.append({
                    "fold": int(fold_idx),
                    **{
                        name: float(value)
                        for name, value in zip(param_names, params)
                    },
                })
            else:
                fold_weights.append({
                    "fold": int(fold_idx),
                    **{
                        name: np.nan
                        for name in param_names
                    },
                })

            # ----------------------------------------------------
            # Null model: intercept only
            # ----------------------------------------------------
            X_train_null = np.ones((len(train_idx), 1))
            X_test_null = np.ones((len(test_idx), 1))

            LL_o[fold_idx], _ = fit_and_score_fold(
                X_train=X_train_null,
                y_train=y_cut[train_idx],
                X_test=X_test_null,
                y_test=y_cut[test_idx],
            )

            # ----------------------------------------------------
            # Upper-bound model
            # Keep same logic as original folded_Rs:
            # fit/test on identity matrix of test set.
            # ----------------------------------------------------
            X_eye = np.eye(len(test_idx))

            LL_max[fold_idx], _ = fit_and_score_fold(
                X_train=X_eye,
                y_train=y_cut[test_idx],
                X_test=X_eye,
                y_test=y_cut[test_idx],
            )

        except Exception as e:
            print(f"[Warning] Fold {fold_idx} failed: {e}")

            fold_weights.append({
                "fold": int(fold_idx),
                **{
                    name: np.nan
                    for name in param_names
                },
            })

    return (
        list(LL_fit),
        list(LL_o),
        list(LL_max),
        fold_weights,
    )


def process_neuron_condition_specific(args):
    """
    Worker function for one neuron.
    """
    X_model, Y, n_neuron, n_folds, feature_names = args

    LLfit, LLo, LLmax, fold_weights = fixed_model_folded_zip(
        X=X_model,
        y=Y[:, n_neuron],
        feature_names=feature_names,
        n_folds=n_folds,
    )

    return n_neuron, LLfit, LLo, LLmax, fold_weights


def build_condition_specific_design(FL, OS, MS):
    """
    Build unified condition-specific design matrix.

    FL is included as the baseline face-vs-landscape regressor.
    OS/MS are split into condition-specific slopes.

    IMPORTANT:
    We do not include raw OS or raw MS because:
        OS = OS_F + OS_L
        MS = MS_F + MS_L
    Including both raw and split regressors would make the design
    rank-deficient.
    """
    FL = np.asarray(FL).squeeze()
    OS = np.asarray(OS).squeeze()
    MS = np.asarray(MS).squeeze()

    mask_F = FL == 1
    mask_L = FL == 0

    OS_F = OS * mask_F
    OS_L = OS * mask_L

    MS_F = MS * mask_F
    MS_L = MS * mask_L

    X_model = np.column_stack([
        FL,
        OS_F,
        OS_L,
        MS_F,
        MS_L,
    ])

    feature_names = [
        "FL",
        "OS_F",
        "OS_L",
        "MS_F",
        "MS_L",
    ]

    return X_model, feature_names


def get_unprocessed_neurons(LLFit_path, n_neurons):
    """
    Resume logic: skip neurons already present in LLfit JSON.
    """
    if os.path.exists(LLFit_path):
        LL_fit = safe_json_load(LLFit_path)

        processed_neurons = np.array(list(LL_fit.keys())).astype(int)
        all_neurons = np.arange(n_neurons)

        run_neurons = all_neurons[
            ~np.in1d(all_neurons, processed_neurons)
        ]

    else:
        run_neurons = np.arange(n_neurons)

    return run_neurons


# ============================================================
# Main
# ============================================================

def main(config_path, max_workers):
    config = load_config(config_path)

    patients = config["patients"]
    data_root = config["paths"]["su_data_path"]
    frame_analysis_path = config["paths"]["video_segmentation"]

    save_base = Path(config["paths"]["model_selection_save_path"])
    save_root = save_base / "condition_specific_slopes"

    events_sigma = config["events_sigma"]
    bin_width = config["bin_width"]
    signal_sigma = config["signal_simga"]
    n_folds = config["model_selection"]["n_folds"]

    check_dir(save_root)

    print("\nStarting fixed condition-specific folded pseudo-R²")
    print("Model: FL + OS_F + OS_L + MS_F + MS_L")
    print(f"N folds: {n_folds}")
    print(f"bin width: {bin_width}")
    print(f"signal smoothing sigma: {signal_sigma}")
    print(f"events smoothing sigma: {events_sigma}")
    print(f"save root: {save_root}")

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------
    X, Y, *_ = read_patients_training_dataset(
        patients,
        data_root,
        bin_width,
    )

    frames_analysis, frame_feature_names = read_frame_analysis(
        frame_analysis_path,
        events_sigma,
        bin_width,
        type="smooth",
    )

    FL = X.squeeze()
    OS = frames_analysis[0]
    MS = frames_analysis[1]

    if signal_sigma > 0:
        Y = scipy.ndimage.gaussian_filter1d(
            Y,
            signal_sigma,
            axis=0,
        )

    print("\nLoaded data")
    print("Y:", Y.shape)
    print("FL:", FL.shape)
    print("OS:", OS.shape)
    print("MS:", MS.shape)
    print("frame feature names:", frame_feature_names)

    assert len(FL) == Y.shape[0], "FL and Y length mismatch"
    assert len(OS) == Y.shape[0], "OS and Y length mismatch"
    assert len(MS) == Y.shape[0], "MS and Y length mismatch"

    # --------------------------------------------------------
    # Build fixed unified design
    # --------------------------------------------------------
    X_model, feature_names = build_condition_specific_design(
        FL=FL,
        OS=OS,
        MS=MS,
    )

    print("\nDesign matrix")
    print("X_model:", X_model.shape)
    print("feature_names:", feature_names)
    print("rank:", np.linalg.matrix_rank(X_model))
    print("n_features:", X_model.shape[1])
    print("face timepoints:", np.sum(FL == 1))
    print("landscape timepoints:", np.sum(FL == 0))

    if np.linalg.matrix_rank(X_model) < X_model.shape[1]:
        raise ValueError(
            "Design matrix is rank-deficient. "
            "Check FL coding and condition-specific regressors."
        )

    # --------------------------------------------------------
    # Output files
    # --------------------------------------------------------
    result_flag = "condition_specific_folded"

    LLFit_path = save_root / f"LLfit_{result_flag}_{n_folds}_{signal_sigma}.json"
    LLo_path = save_root / f"LLo_{result_flag}_{n_folds}_{signal_sigma}.json"
    LLmax_path = save_root / f"LLmax_{result_flag}_{n_folds}_{signal_sigma}.json"

    weights_path = save_root / f"weights_{result_flag}_{n_folds}_{signal_sigma}.json"
    metadata_path = save_root / f"metadata_{result_flag}_{n_folds}_{signal_sigma}.json"

    metadata = {
        "model_label": "FL_OSF_OSL_MSF_MSL",
        "description": "Fixed unified condition-specific ZIP model",
        "features": feature_names,
        "formula": "FR ~ FL + OS_F + OS_L + MS_F + MS_L",
        "notes": [
            "OS_F = OS * (FL == 1)",
            "OS_L = OS * (FL == 0)",
            "MS_F = MS * (FL == 1)",
            "MS_L = MS * (FL == 0)",
            "Raw OS and MS are not included to avoid rank deficiency.",
        ],
        "n_folds": n_folds,
        "bin_width": bin_width,
        "events_sigma": events_sigma,
        "signal_sigma": signal_sigma,
        "n_timepoints": int(Y.shape[0]),
        "n_neurons": int(Y.shape[1]),
        "n_face_timepoints": int(np.sum(FL == 1)),
        "n_landscape_timepoints": int(np.sum(FL == 0)),
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nOutput files")
    print("LLFit:", LLFit_path)
    print("LLo:", LLo_path)
    print("LLmax:", LLmax_path)
    print("weights:", weights_path)
    print("metadata:", metadata_path)

    # --------------------------------------------------------
    # Resume logic
    # --------------------------------------------------------
    run_neurons = get_unprocessed_neurons(
        LLFit_path=LLFit_path,
        n_neurons=Y.shape[1],
    )

    print(f"\nRunning fixed model on {len(run_neurons)} neurons...")

    # --------------------------------------------------------
    # Parallel processing
    # --------------------------------------------------------
    jobs = [
        (
            X_model,
            Y,
            int(n_neuron),
            n_folds,
            feature_names,
        )
        for n_neuron in run_neurons
    ]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_neuron_condition_specific, job)
            for job in tqdm(jobs)
        ]

        for future in tqdm(as_completed(futures), total=len(futures)):
            n_neuron, LLfit, LLo, LLmax, fold_weights = future.result()

            save_LL_results(
                n_neuron=n_neuron,
                LLfit=LLfit,
                LLo=LLo,
                LLmax=LLmax,
                LLFit_path=str(LLFit_path),
                LLo_path=str(LLo_path),
                LLmax_path=str(LLmax_path),
            )

            save_weight_results(
                n_neuron=n_neuron,
                fold_weights=fold_weights,
                weights_path=str(weights_path),
            )

    print("\nDone.")
    print(f"Results saved in: {save_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed unified condition-specific folded ZIP model: "
            "FL + OS_F + OS_L + MS_F + MS_L"
        )
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML config file",
    )

    parser.add_argument(
        "--max-workers",
        type=int,
        default=48,
        help="Number of parallel workers",
    )

    args = parser.parse_args()

    main(
        config_path=args.config,
        max_workers=args.max_workers,
    )