"""Tests for the .spl binary I/O format."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from splinter.io import SplHeader, read_spl, write_spl


def _make_header(n_knots: int = 50, n_samples: int = 1000) -> SplHeader:
    return SplHeader(
        n_knots=n_knots,
        n_samples=n_samples,
        t_start=0.0,
        t_end=100.0,
        strategy_flag=0,
    )


def _make_knots(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 100.0, n)
    y = np.sin(t)
    return t, y


class TestWriteReadRoundtrip:
    def test_basic_roundtrip(self, tmp_path: Path) -> None:
        header = _make_header()
        knots_t, knots_y = _make_knots(header.n_knots)
        path = tmp_path / "test.spl"
        write_spl(path, header, knots_t, knots_y)
        h2, t2, y2 = read_spl(path)

        assert h2.n_knots == header.n_knots
        assert h2.n_samples == header.n_samples
        assert h2.t_start == pytest.approx(header.t_start)
        assert h2.t_end == pytest.approx(header.t_end)
        assert h2.strategy_flag == header.strategy_flag
        np.testing.assert_array_almost_equal(t2, knots_t)
        np.testing.assert_array_almost_equal(y2, knots_y)

    def test_gzip_roundtrip(self, tmp_path: Path) -> None:
        header = _make_header()
        knots_t, knots_y = _make_knots(header.n_knots)
        path = tmp_path / "test.spl"
        write_spl(path, header, knots_t, knots_y, use_gzip=True)
        h2, t2, y2 = read_spl(path)

        assert h2.n_knots == header.n_knots
        np.testing.assert_array_almost_equal(t2, knots_t)
        np.testing.assert_array_almost_equal(y2, knots_y)

    def test_strategy_flags_preserved(self, tmp_path: Path) -> None:
        for flag in [0, 1, 2]:
            header = SplHeader(
                n_knots=10,
                n_samples=100,
                t_start=0.0,
                t_end=1.0,
                strategy_flag=flag,
            )
            knots_t, knots_y = _make_knots(10)
            path = tmp_path / f"flag_{flag}.spl"
            write_spl(path, header, knots_t, knots_y)
            h2, _, _ = read_spl(path)
            assert h2.strategy_flag == flag

    def test_invalid_magic_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.spl"
        path.write_bytes(b"BADMAGIC" + b"\x00" * 100)
        with pytest.raises(ValueError, match="Not a valid .spl file"):
            read_spl(path)

    def test_mismatched_knots_raises(self, tmp_path: Path) -> None:
        header = _make_header(n_knots=10)
        knots_t, knots_y = _make_knots(5)
        path = tmp_path / "bad.spl"
        with pytest.raises(ValueError):
            write_spl(path, header, knots_t, knots_y)

    def test_float_precision_preserved(self, tmp_path: Path) -> None:
        header = _make_header(n_knots=3)
        knots_t = np.array([1.23456789012345, 50.0, 98.76543210987654])
        knots_y = np.array([-1.11111111111111, 0.0, 2.22222222222222])
        path = tmp_path / "precision.spl"
        write_spl(path, header, knots_t, knots_y)
        _, t2, y2 = read_spl(path)
        np.testing.assert_array_equal(t2, knots_t)
        np.testing.assert_array_equal(y2, knots_y)

    def test_gzip_smaller_than_plain(self, tmp_path: Path) -> None:
        header = _make_header(n_knots=500, n_samples=100000)
        knots_t, knots_y = _make_knots(500)
        plain = tmp_path / "plain.spl"
        gz = tmp_path / "gz.spl"
        write_spl(plain, header, knots_t, knots_y, use_gzip=False)
        write_spl(gz, header, knots_t, knots_y, use_gzip=True)
        assert gz.stat().st_size < plain.stat().st_size
