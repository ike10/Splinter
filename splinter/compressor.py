"""Core SplinterCompressor class for spline-based time-series compression."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from splinter.knots import (
    STRATEGIES,
    STRATEGY_FLAGS,
)

StrategyName = Literal["uniform", "adaptive", "error_bounded"]


class SplinterCompressor:
    """Compresses and decompresses time-series data using cubic spline interpolation.

    Parameters:
        n_knots: Number of knot points to use when strategy does not determine it.
        strategy: Knot selection strategy. One of 'uniform', 'adaptive', or
            'error_bounded'.
        epsilon: Target max absolute error for the error_bounded strategy. Ignored
            for other strategies.
    """

    def __init__(
        self,
        n_knots: int = 100,
        strategy: StrategyName = "uniform",
        epsilon: float = 0.01,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Choose from: {list(STRATEGIES)}"
            )
        self.n_knots = n_knots
        self.strategy = strategy
        self.epsilon = epsilon

        self._knot_timestamps: np.ndarray | None = None
        self._knot_values: np.ndarray | None = None
        self._original_n: int | None = None
        self._t_start: float | None = None
        self._t_end: float | None = None
        self._spline: CubicSpline | None = None

    def fit(self, timestamps: np.ndarray, values: np.ndarray) -> "SplinterCompressor":
        """Fit the compressor to the given time-series.

        Args:
            timestamps: 1-D array of monotonically increasing time values.
            values: 1-D array of signal values aligned with timestamps.

        Returns:
            Self, to allow method chaining.

        Raises:
            ValueError: If inputs have incompatible shapes or fewer samples than knots.
        """
        timestamps = np.asarray(timestamps, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)

        if timestamps.ndim != 1 or values.ndim != 1:
            raise ValueError("timestamps and values must be 1-D arrays")
        if len(timestamps) != len(values):
            raise ValueError("timestamps and values must have the same length")
        if len(timestamps) < 2:
            raise ValueError("Need at least 2 data points to fit a spline")

        selector = STRATEGIES[self.strategy]
        if self.strategy == "error_bounded":
            indices = selector(timestamps, values, self.n_knots, self.epsilon)
        else:
            indices = selector(timestamps, values, self.n_knots)

        self._knot_timestamps = timestamps[indices]
        self._knot_values = values[indices]
        self._original_n = len(timestamps)
        self._t_start = float(timestamps[0])
        self._t_end = float(timestamps[-1])
        self._spline = CubicSpline(self._knot_timestamps, self._knot_values)
        return self

    def transform(self, timestamps: np.ndarray | None = None) -> np.ndarray:
        """Reconstruct signal values by evaluating the fitted spline.

        Args:
            timestamps: Query timestamps. If None, uses the training timestamps
                reconstructed from start, end, and original sample count.

        Returns:
            Reconstructed value array.

        Raises:
            RuntimeError: If called before fit().
        """
        if self._spline is None:
            raise RuntimeError("Call fit() before transform()")

        if timestamps is None:
            timestamps = np.linspace(
                self._t_start, self._t_end, self._original_n, dtype=np.float64
            )
        else:
            timestamps = np.asarray(timestamps, dtype=np.float64)

        return self._spline(timestamps)

    def fit_transform(
        self,
        timestamps: np.ndarray,
        values: np.ndarray,
    ) -> np.ndarray:
        """Convenience wrapper that calls fit() then transform().

        Args:
            timestamps: 1-D array of time values.
            values: 1-D array of signal values.

        Returns:
            Reconstructed value array at the original timestamps.
        """
        self.fit(timestamps, values)
        return self.transform(timestamps)

    @property
    def knot_timestamps(self) -> np.ndarray | None:
        """Knot timestamps selected after fitting."""
        return self._knot_timestamps

    @property
    def knot_values(self) -> np.ndarray | None:
        """Knot signal values selected after fitting."""
        return self._knot_values

    @property
    def strategy_flag(self) -> int:
        """Integer flag encoding the strategy used, for file serialization."""
        return STRATEGY_FLAGS[self.strategy]

    @property
    def original_n(self) -> int | None:
        """Number of samples in the original signal."""
        return self._original_n

    @property
    def t_start(self) -> float | None:
        """Start of the original time range."""
        return self._t_start

    @property
    def t_end(self) -> float | None:
        """End of the original time range."""
        return self._t_end

    @property
    def spline(self) -> CubicSpline | None:
        """The fitted CubicSpline object."""
        return self._spline

    def compression_ratio(
        self, original_dtype: np.dtype = np.dtype("float64")
    ) -> float:
        """Ratio of original byte count to compressed byte count.

        Args:
            original_dtype: dtype of the original value array.

        Returns:
            Compression ratio (original bytes / compressed bytes). Values above 1
            indicate space savings.
        """
        if self._original_n is None or self._knot_timestamps is None:
            raise RuntimeError("Call fit() before compression_ratio()")
        original_bytes = self._original_n * original_dtype.itemsize
        knot_bytes = 2 * len(self._knot_timestamps) * 8  # timestamps + values
        header_bytes = 40
        compressed_bytes = header_bytes + knot_bytes
        return original_bytes / compressed_bytes
