"""Tests for benchmark metrics and sweep utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from splinter.benchmark import (
    compression_ratio,
    gzip_baseline_size,
    knot_sweep,
    mae,
    max_error,
    rmse,
)


def _signal(n: int = 500) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 10, n)
    y = np.sin(t)
    return t, y


class TestMetrics:
    def test_rmse_perfect(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        assert rmse(y, y) == pytest.approx(0.0)

    def test_rmse_known(self) -> None:
        orig = np.array([0.0, 0.0, 0.0, 0.0])
        recon = np.array([1.0, 1.0, 1.0, 1.0])
        assert rmse(orig, recon) == pytest.approx(1.0)

    def test_mae_perfect(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        assert mae(y, y) == pytest.approx(0.0)

    def test_mae_known(self) -> None:
        orig = np.array([0.0, 2.0])
        recon = np.array([1.0, 3.0])
        assert mae(orig, recon) == pytest.approx(1.0)

    def test_max_error_perfect(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        assert max_error(y, y) == pytest.approx(0.0)

    def test_max_error_known(self) -> None:
        orig = np.array([0.0, 0.0, 0.0])
        recon = np.array([1.0, 2.0, 3.0])
        assert max_error(orig, recon) == pytest.approx(3.0)

    def test_compression_ratio(self) -> None:
        assert compression_ratio(1000, 100) == pytest.approx(10.0)

    def test_gzip_baseline_size_positive(self) -> None:
        t, y = _signal()
        size = gzip_baseline_size(y)
        assert size > 0
        assert size < len(y) * 8


class TestKnotSweep:
    def test_returns_dataframe(self) -> None:
        t, y = _signal()
        result = knot_sweep(t, y, [10, 50])
        assert isinstance(result, pd.DataFrame)

    def test_columns_present(self) -> None:
        t, y = _signal()
        result = knot_sweep(t, y, [10])
        expected_cols = {
            "knots",
            "compressed_bytes",
            "original_bytes",
            "ratio_vs_raw",
            "ratio_vs_gzip",
            "rmse",
            "mae",
            "max_error",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_row_count_matches_knot_counts(self) -> None:
        t, y = _signal()
        knot_counts = [10, 25, 50, 100]
        result = knot_sweep(t, y, knot_counts)
        assert len(result) == len(knot_counts)

    def test_more_knots_lower_rmse(self) -> None:
        t, y = _signal(1000)
        result = knot_sweep(t, y, [10, 200])
        rmse_small = result[result["knots"] == 10]["rmse"].values[0]
        rmse_large = result[result["knots"] == 200]["rmse"].values[0]
        assert rmse_large < rmse_small

    def test_adaptive_strategy(self) -> None:
        t, y = _signal()
        result = knot_sweep(t, y, [20, 50], strategy="adaptive")
        assert len(result) == 2

    def test_ratio_vs_raw_positive(self) -> None:
        t, y = _signal(2000)
        result = knot_sweep(t, y, [10])
        assert result["ratio_vs_raw"].values[0] > 1.0
