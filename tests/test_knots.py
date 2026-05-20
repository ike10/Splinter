"""Tests for knot selection strategies."""

from __future__ import annotations

import numpy as np

from splinter.knots import (
    select_knots_adaptive,
    select_knots_error_bounded,
    select_knots_uniform,
)


def _signal(n: int = 500) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 10, n)
    y = np.sin(t) + 0.5 * np.sin(3 * t)
    return t, y


class TestUniform:
    def test_returns_correct_count(self) -> None:
        t, y = _signal()
        idx = select_knots_uniform(t, y, 50)
        assert len(idx) == 50

    def test_includes_endpoints(self) -> None:
        t, y = _signal()
        idx = select_knots_uniform(t, y, 10)
        assert 0 in idx
        assert len(t) - 1 in idx

    def test_more_knots_than_samples(self) -> None:
        t, y = _signal(10)
        idx = select_knots_uniform(t, y, 100)
        assert len(idx) == 10

    def test_sorted_output(self) -> None:
        t, y = _signal()
        idx = select_knots_uniform(t, y, 30)
        assert np.all(np.diff(idx) >= 0)


class TestAdaptive:
    def test_returns_at_most_k(self) -> None:
        t, y = _signal()
        idx = select_knots_adaptive(t, y, 50)
        assert len(idx) <= 50

    def test_includes_endpoints(self) -> None:
        t, y = _signal()
        idx = select_knots_adaptive(t, y, 20)
        assert 0 in idx
        assert len(t) - 1 in idx

    def test_sorted_output(self) -> None:
        t, y = _signal()
        idx = select_knots_adaptive(t, y, 40)
        assert np.all(np.diff(idx) >= 0)

    def test_flat_signal_falls_back_to_uniform(self) -> None:
        t = np.linspace(0, 10, 100)
        y = np.ones(100) * 5.0
        idx = select_knots_adaptive(t, y, 10)
        assert len(idx) >= 2


class TestErrorBounded:
    def test_returns_at_most_k(self) -> None:
        t, y = _signal()
        idx = select_knots_error_bounded(t, y, 50)
        assert len(idx) <= 50

    def test_includes_endpoints(self) -> None:
        t, y = _signal()
        idx = select_knots_error_bounded(t, y, 20)
        assert 0 in idx
        assert len(t) - 1 in idx

    def test_sorted_output(self) -> None:
        t, y = _signal()
        idx = select_knots_error_bounded(t, y, 30)
        assert np.all(np.diff(idx) >= 0)

    def test_more_knots_reduces_error(self) -> None:
        from scipy.interpolate import CubicSpline

        t, y = _signal(200)

        def recon_error(k: int) -> float:
            idx = select_knots_error_bounded(t, y, k)
            cs = CubicSpline(t[idx], y[idx])
            return float(np.sqrt(np.mean((y - cs(t)) ** 2)))

        err_small = recon_error(10)
        err_large = recon_error(50)
        assert err_large < err_small
