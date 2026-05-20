"""Knot selection strategies for spline compression."""

from __future__ import annotations

import numpy as np


def select_knots_uniform(
    timestamps: np.ndarray,
    values: np.ndarray,
    k: int,
) -> np.ndarray:
    """Select k evenly spaced indices across the array.

    Args:
        timestamps: 1-D array of time values.
        values: 1-D array of signal values.
        k: Number of knots to select.

    Returns:
        1-D integer array of selected indices, always including the first and last.
    """
    n = len(timestamps)
    if k >= n:
        return np.arange(n)
    indices = np.linspace(0, n - 1, k, dtype=int)
    return indices


def select_knots_adaptive(
    timestamps: np.ndarray,
    values: np.ndarray,
    k: int,
) -> np.ndarray:
    """Select k indices weighted by local curvature using a deterministic scheme.

    Computes the cumulative integral of local curvature and places knots at
    equally-spaced percentiles of that cumulative distribution. This ensures
    complete coverage of the signal while concentrating knots where the signal
    changes fastest.

    Args:
        timestamps: 1-D array of time values.
        values: 1-D array of signal values.
        k: Number of knots to select.

    Returns:
        1-D sorted integer array of selected indices.
    """
    n = len(timestamps)
    if k >= n:
        return np.arange(n)

    # Discrete second derivative as curvature proxy.
    curvature = np.zeros(n)
    if n >= 3:
        curvature[1:-1] = np.abs(np.diff(values, n=2))

    # Smooth curvature and add a floor so flat regions still get knots.
    window = max(1, n // 200)
    kernel = np.ones(window) / window
    smoothed = np.convolve(curvature, kernel, mode="same")
    smoothed = smoothed + smoothed.mean() * 0.1 + 1e-12

    # Build cumulative distribution and invert it to get knot positions.
    cumulative = np.cumsum(smoothed)
    cumulative = cumulative / cumulative[-1]

    # Place k-2 inner knots at equally spaced percentiles.
    inner_k = k - 2
    if inner_k <= 0:
        return np.unique(np.array([0, n - 1], dtype=int))

    targets = np.linspace(0.0, 1.0, inner_k + 2)[1:-1]
    inner_indices = np.searchsorted(cumulative, targets).clip(1, n - 2)

    indices = np.concatenate([[0], inner_indices, [n - 1]])
    return np.unique(indices).astype(int)


def select_knots_error_bounded(
    timestamps: np.ndarray,
    values: np.ndarray,
    k: int,
    epsilon: float = 0.01,
) -> np.ndarray:
    """Iteratively place knots until max reconstruction error falls below epsilon.

    Starts with a minimal set of uniform knots and inserts a new knot at the
    point of highest error each iteration, stopping when the max error is
    below epsilon or k knots have been placed.

    Args:
        timestamps: 1-D array of time values.
        values: 1-D array of signal values.
        k: Maximum number of knots.
        epsilon: Target maximum absolute error.

    Returns:
        1-D sorted integer array of selected indices.
    """
    from scipy.interpolate import CubicSpline  # local import to avoid circular

    n = len(timestamps)
    if k >= n:
        return np.arange(n)

    min_start = min(4, k)
    indices = set(np.linspace(0, n - 1, min_start, dtype=int).tolist())

    for _ in range(k - min_start):
        idx_arr = np.array(sorted(indices), dtype=int)
        cs = CubicSpline(timestamps[idx_arr], values[idx_arr])
        reconstructed = cs(timestamps)
        errors = np.abs(values - reconstructed)
        errors[list(indices)] = 0.0
        if errors.max() <= epsilon:
            break
        next_knot = int(np.argmax(errors))
        indices.add(next_knot)

    return np.array(sorted(indices), dtype=int)


STRATEGIES: dict[str, callable] = {
    "uniform": select_knots_uniform,
    "adaptive": select_knots_adaptive,
    "error_bounded": select_knots_error_bounded,
}

STRATEGY_FLAGS: dict[str, int] = {
    "uniform": 0,
    "adaptive": 1,
    "error_bounded": 2,
}

FLAG_TO_STRATEGY: dict[int, str] = {v: k for k, v in STRATEGY_FLAGS.items()}
