import os 
import gc  
import re 
import sys
import json 
import tqdm
import numpy as np 
import pandas as pd
import argparse 
from pathlib import Path
from collections import defaultdict
from joblib import Parallel, delayed
from typing import Tuple, List, Dict, Union

import scipy
import scipy.ndimage
from scipy.ndimage import gaussian_filter1d
import scipy.stats
from scipy.stats import pearsonr, spearmanr

import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.genmod.families as sgf
from statsmodels.tools import add_constant
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.genmod.families.links import Log
from statsmodels.genmod.families import Binomial, Gamma, InverseGaussian, Gaussian

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from contextlib import contextmanager
from sklearn.model_selection import KFold



# === Spike Quality Metrics ===

def compute_isi(spikes: np.ndarray) -> float:
    """
    Compute the percentage of inter-spike intervals (ISI) shorter than 3 ms.

    Args:
        spikes: 1D array of spike times (in ms).

    Returns:
        Percentage of ISIs < 3 ms. Returns NaN if ISI cannot be computed.
    """
    isi = np.diff(spikes)
    return np.sum(isi < 3) / len(isi) * 100 if len(isi) > 0 else np.nan


def compute_waveform_metrics(waveforms: np.ndarray,
                              cluster: np.ndarray,
                              valid_spikes: np.ndarray) -> Tuple[float, float]:
    """
    Compute waveform signal-to-noise ratio (SNR) and average peak amplitude.

    Args:
        waveforms: Array of waveform data (shape: [N, 2 + T], where T is timepoints).
        cluster: 1D array specifying the (channel, cluster) to filter.
        valid_spikes: Array of valid spike times used for slicing the waveform data.

    Returns:
        Tuple of (SNR, average peak amplitude). Returns NaN if no valid waveforms are available.
    """
    mask = np.all(waveforms[:, :2] == cluster, axis=1)
    wf_cluster = waveforms[mask, 2:]
    wf_valid = wf_cluster[:len(valid_spikes)]

    if len(wf_valid) == 0:
        return np.nan, np.nan

    snr = np.max(np.abs(np.mean(wf_valid, axis=0))) / np.mean(np.std(wf_valid, axis=0))
    peak_amp = np.mean(wf_valid[:, 19])
    return snr, peak_amp


# === Distribution Estimation and Simulation ===

def simulate_zip(n_samples: int,
                 lambda_poisson: float,
                 zero_prob: float) -> np.ndarray:
    """
    Simulate a Zero-Inflated Poisson (ZIP) distribution.

    Args:
        n_samples: Number of samples to generate.
        lambda_poisson: Rate parameter of the Poisson component.
        zero_prob: Probability of extra zeros.

    Returns:
        Array of ZIP-distributed values.
    """
    binom_samples = np.random.binomial(1, 1 - zero_prob, size=n_samples)
    poisson_samples = np.random.poisson(lambda_poisson, size=n_samples)
    return binom_samples * poisson_samples


def corrected_mm_estimators(sample: np.ndarray) -> Tuple[float, float]:
    """
    Compute corrected method-of-moments estimators for the ZIP distribution.

    Args:
        sample: Observed data sample.

    Returns:
        Tuple of (lambda_poisson, zero_prob) parameters.
    """
    m = np.nanmean(sample)
    s2 = np.nanvar(sample, ddof=1)

    lambda_mm = (s2 + m**2) / m - 1
    pi_mm = (s2 - m) / (s2 + m**2 - m)

    if m >= s2:
        lambda_cmme = m
        pi_cmme = 0
    else:
        lambda_cmme = lambda_mm
        pi_cmme = pi_mm

    return lambda_cmme, pi_cmme


def generate_distribution_sample(array: np.ndarray,
                                 dist: str = 'Poisson') -> np.ndarray:
    """
    Generate synthetic data from a fitted distribution.

    Args:
        array: Original data to estimate parameters from.
        dist: Distribution name to sample from. Options: 'Poisson', 'Gamma', 'InvGauss', 'ZIP', 'Normal'.

    Returns:
        Array of generated samples.
    
    Raises:
        AttributeError: If an unsupported distribution name is provided.
    """
    if dist == 'Poisson':
        p_lambda = np.mean(array)
        return scipy.stats.poisson.rvs(p_lambda, size=len(array))

    elif dist == 'Gamma':
        try:
            a_hat, loc_hat, scale_hat = scipy.stats.gamma.fit(array)
        except scipy.stats.FitError:
            return np.array([])
        return scipy.stats.gamma.rvs(a_hat, loc_hat, scale_hat, size=len(array))

    elif dist == 'InvGauss':
        mu_hat, loc_hat, scale_hat = scipy.stats.invgauss.fit(array)
        return scipy.stats.invgauss.rvs(mu_hat, loc_hat, scale_hat, size=len(array))

    elif dist == 'ZIP':
        lambda_poisson, zero_prob = corrected_mm_estimators(array)
        return simulate_zip(len(array), lambda_poisson, zero_prob)

    elif dist == 'Normal':
        mean_val = np.mean(array)
        std_dev = np.std(array)
        return scipy.stats.norm.rvs(loc=mean_val, scale=std_dev, size=len(array))
    
    elif dist == 'Normal2':
        mean_val, std_dev = scipy.stats.norm.fit(array)
        return scipy.stats.norm.rvs(loc=mean_val, scale=std_dev, size=len(array))

    elif dist == 'Bernoulli':
        p = np.clip(np.mean(array), 0, 1)  # Ensure p ∈ [0, 1]
        return scipy.stats.bernoulli.rvs(p, size=len(array))

    else:
        raise AttributeError(f"Distribution '{dist}' not implemented.")


# === Model Selection Utilities ===

def get_zip_llh(y: np.ndarray, x: np.ndarray, params: np.ndarray) -> float:
    """
    Compute the log-likelihood for a Zero-Inflated Poisson (ZIP) model.

    Args:
        y: Target variable array.
        x: Design matrix.
        params: Model parameters.

    Returns:
        Log-likelihood of the ZIP model.
    """
    return statsmodels.discrete.count_model.ZeroInflatedPoisson(y, x).loglike(params)


def circular_shift(data: np.ndarray, shift: int) -> np.ndarray:
    """
    Perform a circular shift along axis 0.

    Args:
        data: Input array.
        shift: Number of indices to shift.

    Returns:
        Shifted array.
    """
    return np.roll(data, shift, axis=0)


def cut_nans(signal: np.ndarray, events: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove rows with NaNs from signal and corresponding rows in events.

    Args:
        signal: Array of signal values.
        events: Array of event values.

    Returns:
        Tuple of cleaned signal and event arrays.
    """
    _inds = ~np.isnan(signal)
    return signal[_inds], events[_inds, :]


def fit_llh(X_train: np.ndarray, Y_train: np.ndarray,
            X_test: np.ndarray, Y_test: np.ndarray) -> float:
    """
    Fit a ZIP model and evaluate it on a test set.

    Args:
        X_train: Training feature matrix.
        Y_train: Training targets.
        X_test: Test feature matrix.
        Y_test: Test targets.

    Returns:
        Log-likelihood on the test set.
    """
    model = statsmodels.discrete.count_model.ZeroInflatedPoisson(Y_train, X_train).fit(disp=0)
    return get_zip_llh(Y_test, X_test, model.params)


def folded_Rs(X: np.ndarray, Y: np.ndarray, n_folds: int = 10,
              only_llfit: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Run K-fold cross-validation on a ZIP model.

    Args:
        X: Feature matrix.
        Y: Target array.
        n_folds: Number of folds.
        only_llfit: If True, compute only model log-likelihood.

    Returns:
        Depending on `only_llfit`, either:
        - Array of log-likelihoods (LL_fit)
        - Tuple of (LL_fit, LL_null_model, LL_upper_bound)
    """
    cut_Y, cut_X = cut_nans(Y.copy(), X.copy())
    full_X = np.column_stack((np.ones(cut_X.shape[0]), cut_X))

    kf = KFold(n_splits=n_folds)
    LL_fit = np.full(n_folds, np.nan)
    LL_o = np.full(n_folds, np.nan)
    LL_max = np.full(n_folds, np.nan)

    for i, (train_idx, test_idx) in enumerate(kf.split(full_X)):
        try:
            if only_llfit:
                LL_fit[i] = fit_llh(full_X[train_idx], cut_Y[train_idx], full_X[test_idx], cut_Y[test_idx])
            else:
                LL_fit[i] = fit_llh(full_X[train_idx], cut_Y[train_idx], full_X[test_idx], cut_Y[test_idx])
                LL_o[i] = fit_llh(np.ones((len(train_idx), 1)), cut_Y[train_idx],
                                  np.ones((len(test_idx), 1)), cut_Y[test_idx])
                #LL_max[i] = fit_llh(np.eye(len(train_idx)), cut_Y[train_idx],
                #                    np.eye(len(test_idx)), cut_Y[test_idx])
                LL_max[i] = fit_llh(np.eye(len(test_idx)), cut_Y[test_idx],
                                    np.eye(len(test_idx)), cut_Y[test_idx])
        except Exception as e:
            print(f"Fold {i} failed: {e}")

    return LL_fit if only_llfit else (LL_fit, LL_o, LL_max)


def process_neuron_folded(X: np.ndarray, Y: np.ndarray,
                          n_neuron: int, n_folds: int) -> Tuple[int, List[float], List[float], List[float]]:
    """
    Run folded model evaluation for a single neuron.

    Args:
        X: Feature matrix.
        Y: Spike rate matrix (neurons as columns).
        n_neuron: Index of the neuron to evaluate.
        n_folds: Number of cross-validation folds.

    Returns:
        Tuple of neuron index, LL_fit, LL_null, LL_max.
    """
    LL_fit, LL_o, LL_max = folded_Rs(X, Y[:, n_neuron], n_folds=n_folds)
    return n_neuron, list(LL_fit), list(LL_o), list(LL_max)


def shuffled_Rs(orig_events: np.ndarray, Y: np.ndarray,
                shuffle_event: int, only_llfit: bool = False,
                n_shuffles: int = 100, n_folds: int = 100,
                return_full: bool = False) -> Union[List[float], Tuple[List[float], List[float], List[float]]]:
    """
    Perform shuffled cross-validation to test statistical significance.

    Args:
        orig_events: Original event design matrix.
        Y: Spike train response.
        shuffle_event: Index of event column to shuffle.
        only_llfit: If True, return only model fit likelihoods.
        n_shuffles: Number of shuffles.
        n_folds: Number of cross-validation folds.
        return_full: If True, return all LLs for each shuffle.

    Returns:
        Depending on flags, list of LL_fit or (LL_fit, LL_o, LL_max).
    """
    LL_fit = np.full(n_shuffles, np.nan) if not return_full else []

    for i in range(n_shuffles):
        shuffled_X = orig_events.copy()
        cut_Y, shuffled_X = cut_nans(Y.copy(), shuffled_X)
        shuffled_X[:, shuffle_event] = circular_shift(shuffled_X[:, shuffle_event], np.random.randint(shuffled_X.shape[0]))

        if i == 0 and not only_llfit: 
            folded_LL_fit, folded_LL_o, folded_LL_max = folded_Rs(shuffled_X, cut_Y, n_folds=n_folds) 
        else: 
            folded_LL_fit = folded_Rs(shuffled_X, cut_Y, n_folds=n_folds, only_llfit=True) 
        
        if return_full:
            LL_fit.append(list(folded_LL_fit))
        else:
            LL_fit[i] = np.nanmean(folded_LL_fit)
            if not only_llfit:
                folded_LL_o = np.nanmean(folded_LL_o)
                folded_LL_max = np.nanmean(folded_LL_max)

    return LL_fit if only_llfit else (LL_fit, list(folded_LL_o), list(folded_LL_max))


def process_neuron_shuffled(X: np.ndarray, Y: np.ndarray,
                            n_neuron: int, n_shuffles: int,
                            n_folds: int = 100, max_flag: bool = False,
                            return_full: bool = False) -> Union[Tuple[int, List[List[float]]],
                                                                Tuple[int, List[List[float]], List[float], List[float]]]:
    """
    Run shuffled model evaluation for a single neuron.

    Args:
        X: Feature matrix.
        Y: Spike rate matrix.
        n_neuron: Neuron index.
        n_shuffles: Number of shuffles.
        n_folds: Number of folds.
        max_flag: Whether to compute baseline and upper-bound log-likelihoods.
        return_full: Return full shuffled results or only mean.

    Returns:
        Neuron index and shuffled LL results.
    """
    LLs_fit = []

    for shuffle_event in range(X.shape[1]):
        if max_flag and shuffle_event == 0:
            LL_fit, LL_o, LL_max = shuffled_Rs(X, Y[:, n_neuron], shuffle_event,
                                               only_llfit=False, n_shuffles=n_shuffles,
                                               n_folds=n_folds, return_full=return_full)
        else:
            LL_fit = shuffled_Rs(X, Y[:, n_neuron], shuffle_event,
                                 only_llfit=True, n_shuffles=n_shuffles,
                                 n_folds=n_folds, return_full=return_full)

        LLs_fit.append(list(LL_fit))

    return (n_neuron, LLs_fit, LL_o, LL_max) if max_flag else (n_neuron, LLs_fit)
    

def save_LL_results(n_neuron: int, LLfit: List[float], LLo: List[float], LLmax: List[float],
                    LLFit_path: str, LLo_path: str, LLmax_path: str) -> None:
    """
    Save model log-likelihood results for a neuron to disk.

    Args:
        n_neuron: Neuron index.
        LLfit: Fitted model log-likelihoods.
        LLo: Null model log-likelihoods.
        LLmax: Upper-bound model log-likelihoods.
        LLFit_path: Path to save LLfit JSON.
        LLo_path: Path to save LLo JSON.
        LLmax_path: Path to save LLmax JSON.
    """
    def read_or_init(path: str) -> Dict[str, List[float]]:
        return json.load(open(path)) if os.path.exists(path) else {}

    LL_fit = read_or_init(LLFit_path)
    LL_o = read_or_init(LLo_path)
    LL_max = read_or_init(LLmax_path)

    LL_fit[str(n_neuron)] = LLfit
    LL_o[str(n_neuron)] = LLo
    LL_max[str(n_neuron)] = LLmax

    json.dump(LL_fit, open(LLFit_path, 'w'))
    json.dump(LL_o, open(LLo_path, 'w'))
    json.dump(LL_max, open(LLmax_path, 'w'))


def save_shuffled_LL_results(LLfit: List[List[float]],
                              LLo: List[float],
                              LLmax: List[float],
                              neuron_savepath: str) -> None:
    """
    Save all shuffled log-likelihoods for a neuron.

    Args:
        LLfit: List of shuffled LLfit values.
        LLo: Null log-likelihoods.
        LLmax: Max log-likelihoods.
        neuron_savepath: Output path for saving JSON.
    """
    LLs = {"LLfit": LLfit, "LLo": LLo, "LLmax": LLmax}
    with open(neuron_savepath, 'w') as outfile:
        json.dump(LLs, outfile)


# === Model Selection Results Utilities ===

def sort_dict(dictionary: Dict[str, Union[float, List[float]]]) -> Dict[str, Union[float, List[float]]]:
    """
    Sort a dictionary by its integer keys.

    Args:
        dictionary: Dictionary with string keys that are integer-representable.

    Returns:
        Dictionary sorted by key (converted to int).
    """
    return dict(sorted(dictionary.items(), key=lambda x: int(x[0])))


def read_rsq(path: str, type_flag: str = 'folded', n: int = 100, sigma: float = 0) -> Tuple[Dict, Dict, Dict]:
    """
    Read LLfit, LLo, and LLmax JSONs from disk.

    Args:
        path: Path to directory containing files.
        type_flag: Either 'folded' or 'shuffled' for filename format.
        n: Number of folds or shuffles used.
        sigma: Smoothing sigma used in model selection.

    Returns:
        Tuple of dictionaries (LLfit, LLo, LLmax).
    """
    LLfit_path = os.path.join(path, f'LLfit_{type_flag}_{n}_{sigma}.json')
    LLo_path = os.path.join(path, f'LLo_{type_flag}_{n}_{sigma}.json')
    LLmax_path = os.path.join(path, f'LLmax_{type_flag}_{n}_{sigma}.json')

    with open(LLfit_path, 'r') as f:
        LLfit = json.load(f)
    with open(LLo_path, 'r') as f:
        LLo = json.load(f)
    with open(LLmax_path, 'r') as f:
        LLmax = json.load(f)

    return sort_dict(LLfit), sort_dict(LLo), sort_dict(LLmax)


def get_rsq_folded(LLfit: Dict, LLo: Dict, LLmax: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute McFadden's R² and full R² from log-likelihood values.

    Args:
        LLfit: Fitted model log-likelihoods.
        LLo: Null model log-likelihoods.
        LLmax: Max/ideal model log-likelihoods.

    Returns:
        Tuple of arrays (R_McFadden, R_full).
    """
    LLsfit = np.array(list(LLfit.values()))
    LLso = np.array(list(LLo.values()))
    LLsmax = np.array(list(LLmax.values()))

    R_McFadden = 1 - (LLsfit / LLso)
    R_full = (LLsfit - LLso) / (LLsmax - LLso)

    return R_McFadden, R_full


def get_sorted_files(savefolder: str) -> List[str]:
    """
    Return filenames from a folder sorted by neuron index.

    Args:
        savefolder: Folder containing neuron result files.

    Returns:
        List of sorted filenames.
    """
    files = os.listdir(savefolder)
    return sorted(files, key=lambda x: int(x.split('_')[1]))


def read_lls_neuron(savefolder: str, files: List[str], neuron_n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load LLfit, LLo, LLmax for a single neuron from file.

    Args:
        savefolder: Folder where neuron LLs are stored.
        files: Sorted list of filenames.
        neuron_n: Neuron index.

    Returns:
        Tuple of arrays (LLfit, LLo, LLmax).
    """
    with open(os.path.join(savefolder, files[neuron_n]), 'r') as f:
        tmp_LLs = json.load(f)

    LLfit = np.array(tmp_LLs['LLfit'])
    LLo = np.array(tmp_LLs['LLo'])
    LLmax = np.array(tmp_LLs['LLmax'])

    return LLfit, LLo, LLmax


def get_rsq_shuffled(LLfit: np.ndarray, LLo: np.ndarray, LLmax: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute R² values for shuffled log-likelihood matrices.

    Args:
        LLfit: Array of fitted LLs (shuffles x events).
        LLo: Array of null LLs (events).
        LLmax: Array of max LLs (events).

    Returns:
        Tuple of arrays (R_McFadden, R_full).
    """
    tiled_LLso = np.repeat(np.expand_dims(LLo, axis=(0, 1)), LLfit.shape[0], axis=0)
    tiled_LLso = np.repeat(tiled_LLso, LLfit.shape[1], axis=1)

    tiled_LLsmax = np.repeat(np.expand_dims(LLmax, axis=(0, 1)), LLfit.shape[0], axis=0)
    tiled_LLsmax = np.repeat(tiled_LLsmax, LLfit.shape[1], axis=1)

    R_McFadden = 1 - (LLfit / tiled_LLso)
    R_full = (LLfit - tiled_LLso) / (tiled_LLsmax - tiled_LLso)

    return R_McFadden, R_full


def rsquare_significance_neuron(R_orig: np.ndarray, R_shuffled: np.ndarray,
                                method: str = 'mean', prcentile: int = 95) -> np.ndarray:
    """
    Determine which shuffled R² values are significantly lower than original.

    Args:
        R_orig: Original R² values (events).
        R_shuffled: Shuffled R² matrix (events x shuffles).
        method: Statistical comparison method ('mean', 'median', or 'mannwhitney').
        prcentile: Percentile threshold for significance.

    Returns:
        Binary array indicating significance for each event.
    """
    if method == 'mannwhitney':
        results = [
            scipy.stats.mannwhitneyu(R_shuffled[event, :], R_orig,
                                     alternative='less', nan_policy='omit')[1] <= 0.05
            for event in range(R_shuffled.shape[0])
        ]
    else:
        threshold = np.nanmean(R_orig) if method == 'mean' else np.nanmedian(R_orig)
        results = [
            np.nanpercentile(R_shuffled[event, :], prcentile) < threshold
            for event in range(R_shuffled.shape[0])
        ]

    return np.array(results)


def load_specificity_results(model_selection_path: str, n_shuffles: int,
                             n_folds: int, sigma: float) -> np.ndarray:
    """
    Load full-trial specificity array.

    Args:
        model_selection_path: Directory path to model selection results.
        n_shuffles: Number of shuffles used.
        n_folds: Number of folds used.
        sigma: Smoothing parameter.

    Returns:
        Loaded numpy array of specificity values.
    """
    filename = f"specificity_shuffled_{n_shuffles}_folded_{n_folds}_sigma_{sigma}.npy"
    file_path = Path(model_selection_path) / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Specificity file not found: {file_path}")

    return np.load(file_path, allow_pickle=True)


def load_half_trial_specificity_results(model_selection_path: str, n_shuffles: int,
                                        n_folds: int, sigma: float) -> Dict[str, np.ndarray]:
    """
    Load half-trial specificity dictionary with keys 'face' and 'landscape'.

    Args:
        model_selection_path: Directory path to model selection results.
        n_shuffles: Number of shuffles used.
        n_folds: Number of folds used.
        sigma: Smoothing parameter.

    Returns:
        Dictionary with 'face' and 'landscape' as keys and arrays as values.
    """
    filename = f"specificity_half_trials_shuffled_{n_shuffles}_folded_{n_folds}_sigma_{sigma}.npy"
    file_path = Path(model_selection_path) / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Half trial specificity file not found: {file_path}")

    return np.load(file_path, allow_pickle=True).item()


# === Correlation analysis ===

def smooth_Y(x: np.ndarray, sigma: float) -> np.ndarray:
    """
    Apply Gaussian smoothing to a 2D array along each column.

    Args:
        x: Input 2D array (trials x neurons).
        sigma: Standard deviation for Gaussian kernel.

    Returns:
        Smoothed 2D array.
    """
    return scipy.ndimage.gaussian_filter1d(x, sigma, axis=0)


def min_max_scale_Y(x: np.ndarray) -> np.ndarray:
    """
    Normalize a 2D array using min-max scaling per column.

    Args:
        x: Input 2D array.

    Returns:
        Scaled array with values in range [0, 1] for each neuron.
    """
    return (x - np.nanmin(x, axis=0)) / (np.nanmax(x, axis=0) - np.nanmin(x, axis=0))


def zscore_Y(x: np.ndarray) -> np.ndarray:
    """
    Apply z-score normalization per column of a 2D array.

    Args:
        x: Input 2D array.

    Returns:
        Z-scored array with mean 0 and std 1 per column.
    """
    return scipy.stats.zscore(x, axis=0, nan_policy='omit')


def del_nan(x: np.ndarray) -> np.ndarray:
    """
    Replace NaNs in a numpy array with zeros.

    Args:
        x: Input array.

    Returns:
        Array with NaNs replaced by 0.
    """
    return np.nan_to_num(x, nan=0)


# === Decoding ===

def fit_population_decoder_continuous_kfold(
    Y: np.ndarray,
    X_true: np.ndarray,
    subset_size: int,
    seed: int,
    n_splits: int = 100,
    model_type: str = 'ZIP'
) -> tuple:
    """
    Run decoding across KFold splits using the selected GLM model type.
    Returns:
        - Full-length prediction (with NaNs if a fold failed)
        - Full-length ground truth
    """
    np.random.seed(seed)
    Y = np.nan_to_num(Y)
    X_true = np.array(X_true).flatten()

    neuron_indices = np.random.choice(Y.shape[1], size=subset_size, replace=False)
    Y_subset = Y[:, neuron_indices]

    kf = KFold(n_splits=n_splits, shuffle=True)

    X_pred_full = np.full_like(X_true, np.nan, dtype=np.float64)

    for train_idx, test_idx in kf.split(Y_subset):

        Y_train = Y_subset[train_idx, :]
        Y_test = Y_subset[test_idx, :]
        X_train = X_true[train_idx]
        X_test = X_true[test_idx]

        Y_train_const = add_constant(Y_train, has_constant='add')
        Y_test_const = add_constant(Y_test, has_constant='add')

        if model_type == 'Bernoulli':
            X_train = np.clip(X_train, 0, 1)
            X_test = np.clip(X_test, 0, 1)

        try:
            if model_type == 'ZIP':
                model = ZeroInflatedPoisson(X_train, Y_train_const)
            elif model_type == 'Bernoulli':
                model = GLM(X_train, Y_train_const, family=Binomial())
            elif model_type == 'Gamma':
                model = GLM(X_train, Y_train_const, family=Gamma())
            elif model_type == 'InvGauss':
                model = GLM(X_train, Y_train_const, family=InverseGaussian())
            elif model_type == 'Gauss':
                model = GLM(X_train, Y_train_const, family=Gaussian())
            else:
                raise ValueError(f"Unsupported model_type '{model_type}'.")

            with suppress_output():
                result = model.fit(disp=0)

            X_pred = result.predict(Y_test_const)
            X_pred_full[test_idx] = X_pred

        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
            print(f"[Warning] Fold skipped due to model fitting error ({model_type}): {e}")
            continue
        
        del Y_train, Y_test, X_train, X_test, X_pred, model
        if 'result' in locals():
            del result
        gc.collect()

    return X_pred_full

@contextmanager
def suppress_output():
    with open(os.devnull, 'w') as fnull:
        old_stderr = sys.stderr
        old_stdout = sys.stdout
        try:
            sys.stderr = fnull
            sys.stdout = fnull
            yield
        finally:
            sys.stderr = old_stderr
            sys.stdout = old_stdout

def run_decoding_prediction(X, Y, subset_size, seed, model_type, n_folds, save_path):
    pred_file = save_path / f"predictions_subset_{subset_size}_seed_{seed}.npy"
    if pred_file.exists():
        return f"Exists: {pred_file.name}"
    try:
        preds = fit_population_decoder_continuous_kfold(Y, X, subset_size, seed, n_splits=n_folds, model_type=model_type)
        np.save(pred_file, {"pred": preds})
        return f"Saved: {pred_file.name}"
    except Exception as e:
        return f"Failed: {pred_file.name} with error {e}"


def run_bootstrap_predictions(
    X: np.ndarray,
    Y: np.ndarray,
    n_folds: int,
    model_type: str,
    args: argparse.Namespace,
    save_path: Path
) -> None:
    subset_sizes = np.arange(args.step, Y.shape[1] + 1, args.step)
    save_path.mkdir(parents=True, exist_ok=True)

    tasks = []
    for n in subset_sizes:
        n_iters = 1 if n == subset_sizes[-1] else args.iterations
        for seed in range(n_iters):
            tasks.append((X, Y, n, seed, model_type, n_folds, save_path))

    results = Parallel(n_jobs=args.n_jobs)(
        delayed(run_decoding_prediction)(*task) for task in tqdm.tqdm(tasks, desc="Decoding tasks")
    )

    for res in results:
        print(res)

def run_bootstrap_predictions_by_region(X, Y, regions, n_folds, model_type, args, save_path):
    unique_regions = np.unique(regions)
    for region in unique_regions:
        region_mask = regions == region
        region_Y = Y[:, region_mask]
        if region_Y.shape[1] < args.step:
            print(f"[Skipping] Region '{region}' has too few neurons.")
            continue

        print(f"[Region: {region}] {region_Y.shape[1]} neurons")
        region_output = save_path / f"region_{region}"
        region_output.mkdir(parents=True, exist_ok=True)

        subset_sizes = np.arange(args.step, region_Y.shape[1] + 1, args.step)
        tasks = []
        for n in subset_sizes:
            n_iters = 1 if n == subset_sizes[-1] else args.iterations
            for seed in range(n_iters):
                tasks.append((X, region_Y, n, seed, model_type, n_folds, region_output))

        results = Parallel(n_jobs=args.n_jobs)(
            delayed(run_decoding_prediction)(*task) for task in tqdm.tqdm(tasks, desc=f"Region {region}")
        )

        for res in results:
            print(res)


def load_decoding_predictions(folder: str) -> dict:

    pattern = re.compile(r"predictions_subset_(\d+)_seed_\d+\.npy")
    folder = Path(folder)
    result = defaultdict(list)

    for file in tqdm.tqdm(os.listdir(folder)):
        match = pattern.match(file)
        if match:
            subset_size = int(match.group(1))
            data = np.load(folder / file, allow_pickle=True).item()
            result[subset_size].append(data["pred"])

    return dict(result)


def compute_decoding_scores(preds_dict, true, sigma=None, metric="pearson"):
    scores = {}

    for k, trials in preds_dict.items():
        k_scores = []
        for pred in trials:
            pred_s = gaussian_filter1d(pred, sigma) if sigma else pred

            try:
                if metric == "pearson":
                    score = pearsonr(pred_s, true)[0]
                elif metric == "spearmanr":
                    score = spearmanr(pred_s, true)[0]
                elif metric == "cosine":
                    score = cosine_similarity(pred_s.reshape(1, -1), true.reshape(1, -1))[0, 0]
                else:
                    raise ValueError("Unsupported metric")
            except Exception:
                score = np.nan
            k_scores.append(score)
        scores[k] = k_scores

    return scores


def load_decoding_predictions_by_region(base_path):
 
    base_path = Path(base_path)
    region_dirs = [d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("region_")]
    pattern = re.compile(r"predictions_subset_(\d+)_seed_\d+\.npy")
    
    all_data = dict()
    
    for region_dir in region_dirs:
        region_name = region_dir.name.replace("region_", "")
        region_results = defaultdict(list)
        
        for file in region_dir.iterdir():
            match = pattern.match(file.name)
            if match:
                subset_size = int(match.group(1))
                data = np.load(file, allow_pickle=True).item()
                region_results[subset_size].append(data["pred"])
        
        all_data[region_name] = dict(region_results)
    
    return all_data


def compute_decoding_region_scores(preds_by_subset, true, sigma=None, metric='pearson'):
    scores = {}
    for k, preds in preds_by_subset.items():
        k_scores = []
        for pred in preds:
            pred_s = gaussian_filter1d(pred, sigma) if sigma else pred

            if metric.lower() == "spearman": 
                score = spearmanr(pred_s, true)[0]
            elif metric.lower() == "pearson": 
                score = pearsonr(pred_s, true)[0]

            k_scores.append(score)
        scores[k] = k_scores
    return scores