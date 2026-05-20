"""Benchmark Splinter on a synthetic ECG-like signal.

Uses a sum of harmonics to simulate a biomedical ECG waveform. This example
does not require a network download. Saves a plot to docs/plots/ecg_signal.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PLOT_DIR = ROOT / "docs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLES = 50_000
FS = 500.0
KNOT_COUNTS = [10, 25, 50, 100, 250, 500, 1000, 2000]


def generate_ecg(n: int, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic ECG-like signal as a sum of harmonics."""
    t = np.arange(n, dtype=np.float64) / fs
    hr = 1.2
    y = (
        0.5 * np.sin(2 * np.pi * hr * t)
        + 0.3 * np.sin(2 * np.pi * 2 * hr * t)
        + 0.15 * np.sin(2 * np.pi * 3 * hr * t)
        + 0.08 * np.sin(2 * np.pi * 5 * hr * t)
        + 0.04 * np.sin(2 * np.pi * 8 * hr * t)
    )
    rng = np.random.default_rng(0)
    y += 0.02 * rng.standard_normal(n)
    return t, y


def main() -> None:
    from splinter.benchmark import knot_sweep, plot_sweep

    timestamps, values = generate_ecg(N_SAMPLES, FS)

    print("Dataset: Synthetic ECG-like signal")
    print(f"Samples: {len(values):,}")
    print(f"Sample rate: {FS} Hz, duration: {timestamps[-1]:.1f} s")
    print(f"Value range: [{values.min():.3f}, {values.max():.3f}]")

    print("\nRunning knot sweep (uniform)...")
    results_uniform = knot_sweep(timestamps, values, KNOT_COUNTS, strategy="uniform")

    print("Running knot sweep (adaptive)...")
    results_adaptive = knot_sweep(timestamps, values, KNOT_COUNTS, strategy="adaptive")

    print("\nUniform strategy results:")
    print(
        results_uniform[
            ["knots", "ratio_vs_raw", "ratio_vs_gzip", "rmse", "mae", "max_error"]
        ].to_string(index=False, float_format="{:.4f}".format)
    )

    print("\nAdaptive strategy results:")
    print(
        results_adaptive[
            ["knots", "ratio_vs_raw", "ratio_vs_gzip", "rmse", "mae", "max_error"]
        ].to_string(index=False, float_format="{:.4f}".format)
    )

    plot_path = PLOT_DIR / "ecg_signal.png"
    plot_sweep(
        results_uniform,
        title="Synthetic ECG: Compression vs Reconstruction Error",
        save_path=str(plot_path),
    )
    print(f"\nPlot saved to {plot_path}")


if __name__ == "__main__":
    main()
