"""Benchmark Splinter on the UCI Beijing PM2.5 Air Quality dataset.

Downloads the dataset on first run and caches it locally. Runs a knot sweep
comparing uniform and adaptive strategies. Saves a benchmark plot to
docs/plots/air_quality.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CACHE_DIR = ROOT / "data"
CACHE_DIR.mkdir(exist_ok=True)
CACHE_FILE = CACHE_DIR / "beijing_pm25.csv"
PLOT_DIR = ROOT / "docs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00381/PRSA_data_2010.1.1-2014.12.31.csv"
)
N_SAMPLES = 40_000
KNOT_COUNTS = [10, 25, 50, 100, 250, 500, 1000]


def load_dataset() -> pd.DataFrame:
    if CACHE_FILE.exists():
        print(f"Loading cached dataset from {CACHE_FILE}")
        return pd.read_csv(CACHE_FILE)

    print("Downloading UCI Beijing PM2.5 dataset...")
    import urllib.request

    with urllib.request.urlopen(DATASET_URL, timeout=60) as resp:
        raw = resp.read()

    from io import StringIO

    df = pd.read_csv(StringIO(raw.decode("utf-8")))
    df = df.dropna(subset=["pm2.5"])
    df = df.reset_index(drop=True)
    df["timestamp"] = np.arange(len(df), dtype=np.float64)
    df["value"] = df["pm2.5"].to_numpy(dtype=np.float64)
    out = df[["timestamp", "value"]]
    out.to_csv(CACHE_FILE, index=False)
    print(f"Cached to {CACHE_FILE}")
    return out


def main() -> None:
    from splinter.benchmark import knot_sweep, plot_sweep

    df = load_dataset()
    df = df.head(N_SAMPLES).copy()
    df["timestamp"] = np.arange(len(df), dtype=np.float64)

    timestamps = df["timestamp"].to_numpy(dtype=np.float64)
    values = df["value"].to_numpy(dtype=np.float64)

    print("\nDataset: UCI Beijing PM2.5 Air Quality")
    print(f"Samples: {len(values):,}")
    print(f"Value range: [{values.min():.1f}, {values.max():.1f}] ug/m3")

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

    plot_path = PLOT_DIR / "air_quality.png"
    plot_sweep(
        results_uniform,
        title="Beijing PM2.5: Compression vs Reconstruction Error (uniform)",
        save_path=str(plot_path),
    )
    print(f"\nPlot saved to {plot_path}")

    combined_path = PLOT_DIR / "air_quality_comparison.png"
    _plot_comparison(results_uniform, results_adaptive, combined_path)
    print(f"Comparison plot saved to {combined_path}")


def _plot_comparison(
    df_uniform: pd.DataFrame,
    df_adaptive: pd.DataFrame,
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for df, label, color in [
        (df_uniform, "Uniform", "#2196F3"),
        (df_adaptive, "Adaptive", "#4CAF50"),
    ]:
        ax1.plot(
            df["knots"],
            df["ratio_vs_raw"],
            marker="o",
            label=f"{label} ratio",
            color=color,
        )

    ax1.set_xlabel("Number of Knots")
    ax1.set_ylabel("Compression Ratio vs Raw")
    ax1.set_title("Compression Ratio")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    for df, label, color in [
        (df_uniform, "Uniform", "#2196F3"),
        (df_adaptive, "Adaptive", "#4CAF50"),
    ]:
        ax2.plot(df["knots"], df["rmse"], marker="o", label=label, color=color)

    ax2.set_xlabel("Number of Knots")
    ax2.set_ylabel("RMSE")
    ax2.set_title("Reconstruction Error (RMSE)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Beijing PM2.5: Uniform vs Adaptive Knots")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt_close

    plt_close.close(fig)


if __name__ == "__main__":
    main()
