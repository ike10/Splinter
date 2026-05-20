"""Tests for the Click CLI commands."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from splinter.cli import main


@pytest.fixture()
def sample_csv(tmp_path):
    t = np.linspace(0, 10, 500)
    y = np.sin(t)
    df = pd.DataFrame({"timestamp": t, "value": y})
    path = tmp_path / "signal.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture()
def sample_spl(tmp_path, sample_csv):
    spl_path = tmp_path / "signal.spl"
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "compress",
            str(sample_csv),
            str(spl_path),
            "--knots",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output
    return spl_path


class TestCompressCommand:
    def test_basic_compress(self, tmp_path, sample_csv):
        runner = CliRunner()
        out = tmp_path / "out.spl"
        result = runner.invoke(
            main, ["compress", str(sample_csv), str(out), "--knots", "50"]
        )
        assert result.exit_code == 0, result.output
        assert out.exists()
        assert "Ratio:" in result.output

    def test_compress_with_gzip(self, tmp_path, sample_csv):
        runner = CliRunner()
        out = tmp_path / "out.spl"
        result = runner.invoke(
            main, ["compress", str(sample_csv), str(out), "--knots", "50", "--gzip"]
        )
        assert result.exit_code == 0, result.output
        assert out.exists()

    def test_compress_adaptive_strategy(self, tmp_path, sample_csv):
        runner = CliRunner()
        out = tmp_path / "out.spl"
        result = runner.invoke(
            main,
            [
                "compress",
                str(sample_csv),
                str(out),
                "--knots",
                "30",
                "--strategy",
                "adaptive",
            ],
        )
        assert result.exit_code == 0, result.output

    def test_compress_missing_column_fails(self, tmp_path, sample_csv):
        runner = CliRunner()
        out = tmp_path / "out.spl"
        result = runner.invoke(
            main,
            [
                "compress",
                str(sample_csv),
                str(out),
                "--column",
                "nonexistent",
            ],
        )
        assert result.exit_code != 0

    def test_compress_missing_time_column_fails(self, tmp_path, sample_csv):
        runner = CliRunner()
        out = tmp_path / "out.spl"
        result = runner.invoke(
            main,
            [
                "compress",
                str(sample_csv),
                str(out),
                "--time-column",
                "nonexistent",
            ],
        )
        assert result.exit_code != 0


class TestDecompressCommand:
    def test_basic_decompress(self, tmp_path, sample_spl):
        runner = CliRunner()
        out = tmp_path / "out.csv"
        result = runner.invoke(main, ["decompress", str(sample_spl), str(out)])
        assert result.exit_code == 0, result.output
        assert out.exists()
        df = pd.read_csv(out)
        assert "timestamp" in df.columns
        assert "value" in df.columns
        assert len(df) == 500

    def test_decompress_output_mentions_samples(self, tmp_path, sample_spl):
        runner = CliRunner()
        out = tmp_path / "out.csv"
        result = runner.invoke(main, ["decompress", str(sample_spl), str(out)])
        assert "Samples:" in result.output


class TestBenchmarkCommand:
    def test_benchmark_runs(self, tmp_path, sample_csv):
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "benchmark",
                str(sample_csv),
                "--knot-sweep",
                "10,50",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "knots" in result.output

    def test_benchmark_saves_report(self, tmp_path, sample_csv):
        runner = CliRunner()
        report = tmp_path / "report.md"
        result = runner.invoke(
            main,
            [
                "benchmark",
                str(sample_csv),
                "--knot-sweep",
                "10,50",
                "--output",
                str(report),
            ],
        )
        assert result.exit_code == 0, result.output
        assert report.exists()
        content = report.read_text()
        assert "Splinter" in content


class TestPlotCommand:
    def test_plot_saves_png(self, tmp_path, sample_csv, sample_spl):
        runner = CliRunner()
        png = tmp_path / "preview.png"
        result = runner.invoke(
            main,
            [
                "plot",
                str(sample_spl),
                "--original",
                str(sample_csv),
                "--save",
                str(png),
            ],
        )
        assert result.exit_code == 0, result.output
        assert png.exists()

    def test_plot_without_original_saves_file(self, tmp_path, sample_spl):
        runner = CliRunner()
        png = tmp_path / "no_original.png"
        result = runner.invoke(
            main,
            ["plot", str(sample_spl), "--save", str(png)],
        )
        assert result.exit_code == 0, result.output
        assert png.exists()
