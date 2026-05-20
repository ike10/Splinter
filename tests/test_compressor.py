"""Tests for SplinterCompressor."""

from __future__ import annotations

import numpy as np
import pytest

from splinter.compressor import SplinterCompressor


def _sine_wave(n: int = 1000, periods: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 2 * np.pi * periods, n)
    y = np.sin(t) + 0.1 * np.sin(5 * t)
    return t, y


class TestSplinterCompressorUniform:
    def test_fit_transform_roundtrip_rmse(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=200, strategy="uniform")
        reconstructed = comp.fit_transform(t, y)
        error = np.sqrt(np.mean((y - reconstructed) ** 2))
        assert error < 0.05, f"RMSE {error:.4f} exceeds threshold 0.05"

    def test_fit_stores_knots(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=50)
        comp.fit(t, y)
        assert comp.knot_timestamps is not None
        assert len(comp.knot_timestamps) == 50
        assert len(comp.knot_values) == 50

    def test_transform_without_fit_raises(self) -> None:
        comp = SplinterCompressor()
        with pytest.raises(RuntimeError):
            comp.transform()

    def test_transform_with_custom_timestamps(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=100)
        comp.fit(t, y)
        query = np.linspace(t[0], t[-1], 500)
        result = comp.transform(query)
        assert result.shape == (500,)

    def test_compression_ratio_greater_than_one(self) -> None:
        t, y = _sine_wave(n=10000)
        comp = SplinterCompressor(n_knots=50)
        comp.fit(t, y)
        ratio = comp.compression_ratio()
        assert ratio > 1.0

    def test_invalid_strategy_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown strategy"):
            SplinterCompressor(strategy="bogus")

    def test_mismatched_lengths_raises(self) -> None:
        comp = SplinterCompressor()
        with pytest.raises(ValueError):
            comp.fit(np.arange(10, dtype=float), np.arange(9, dtype=float))

    def test_more_knots_than_samples(self) -> None:
        t = np.linspace(0, 1, 5)
        y = np.sin(t)
        comp = SplinterCompressor(n_knots=100)
        comp.fit(t, y)
        assert len(comp.knot_timestamps) == 5

    def test_strategy_flag_uniform(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=10, strategy="uniform")
        comp.fit(t, y)
        assert comp.strategy_flag == 0

    def test_fit_returns_self(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=10)
        result = comp.fit(t, y)
        assert result is comp


class TestSplinterCompressorAdaptive:
    def test_adaptive_rmse(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=100, strategy="adaptive")
        reconstructed = comp.fit_transform(t, y)
        error = np.sqrt(np.mean((y - reconstructed) ** 2))
        assert error < 0.1

    def test_adaptive_strategy_flag(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=10, strategy="adaptive")
        comp.fit(t, y)
        assert comp.strategy_flag == 1


class TestSplinterCompressorErrorBounded:
    def test_error_bounded_flag(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=50, strategy="error_bounded")
        comp.fit(t, y)
        assert comp.strategy_flag == 2

    def test_error_bounded_rmse(self) -> None:
        t, y = _sine_wave()
        comp = SplinterCompressor(n_knots=100, strategy="error_bounded", epsilon=0.001)
        reconstructed = comp.fit_transform(t, y)
        error = np.sqrt(np.mean((y - reconstructed) ** 2))
        assert error < 0.1
