import numpy as np
import pandas as pd
from pathlib import Path
from typing import Union, List, Optional, Tuple


def check_dir(paths: Union[str, Path, List[Union[str, Path]]]) -> None:
    """
    Ensure that one or list of directories exist. Create them if they do not.

    Args:
        paths: A single path or a list of paths (as strings or Path objects).
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]

    for path in paths:
        path = Path(path)
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)


def get_one_hot(Y: Union[List, np.ndarray, pd.Series]) -> np.ndarray:
    """
    Convert a list or array of categorical values into one-hot encoded format.

    Args:
        Y: Array-like input of categorical values.

    Returns:
        Transposed one-hot encoded numpy array (classes x samples).
    """
    return np.array(pd.get_dummies(Y)).T.astype(int)


def pad_array(arr: Union[List[float], np.ndarray],
              target_length: int,
              pad_value: float = np.nan) -> np.ndarray:
    """
    Pad or truncate an array to a specified target length.

    Args:
        arr: Input array.
        target_length: Desired output length.
        pad_value: Value used for padding if arr is shorter than target_length.

    Returns:
        Padded or truncated numpy array.
    """
    arr = np.asarray(arr, dtype=float if np.isnan(pad_value) else None)
    target_length = int(target_length)
    if arr.shape[0] >= target_length:
        return arr[:target_length]

    padded = np.full((target_length,), pad_value, dtype=arr.dtype)
    padded[:arr.shape[0]] = arr
    return padded


def apply_every_n_elements(arr: np.ndarray,
                           n: int,
                           method: str = 'sum') -> np.ndarray:
    """
    Apply a reduction (sum or mean) to every n elements of an array.

    Args:
        arr: 1D numpy array.
        n: Number of elements per group.
        method: Aggregation method - 'sum' or 'mean'.

    Returns:
        Reduced 1D numpy array.
    """
    if n <= 0:
        raise ValueError("n must be greater than 0")

    truncated_len = len(arr) - (len(arr) % n)
    arr = arr[:truncated_len]
    reshaped_arr = arr.reshape(-1, n)

    if method == 'sum':
        return np.sum(reshaped_arr, axis=1)
    elif method == 'mean':
        return np.mean(reshaped_arr, axis=1)
    else:
        raise ValueError("Unsupported method. Use 'sum' or 'mean'.")


def reorder_regions(labels: List[str],
                    counts: List[int]) -> Tuple[List[str], List[int]]:
    """
    Reorder regions and counts according to a predefined anatomical order.

    Args:
        labels: List of region labels.
        counts: List of corresponding counts.

    Returns:
        Tuple of (sorted_labels, sorted_counts).
    """
    order = ['EC, L', 'aHC, L', 'pHC, L', 'Amyg, L', 'Amyg, R', 'pHC, R', 'aHC, R', 'EC, R']
    order_dict = {region: i for i, region in enumerate(order)}
    sorted_indices = sorted(range(len(labels)), key=lambda i: order_dict.get(labels[i], float('inf')))
    sorted_labels = [labels[i] for i in sorted_indices]
    sorted_counts = [counts[i] for i in sorted_indices]
    return sorted_labels, sorted_counts


def format_p_value(p: float) -> str:
    """
    Format a p-value for display in plots.

    Args:
        p: P-value to format.

    Returns:
        Formatted string like 'p < 0.001' or 'p = 0.045'.
    """
    if p < 0.001:
        return "p < 0.001"
    elif p < 0.01:
        return "p < 0.01"
    elif p < 0.05:
        return "p < 0.05"
    else:
        return f"p = {p:.2f}"