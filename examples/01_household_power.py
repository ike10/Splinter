"""Benchmark Splinter on UCI Individual Household Electric Power Consumption dataset.

Downloads the dataset on first run and caches it locally. Runs a knot sweep
comparing uniform and adaptive strategies. Saves a benchmark plot to
docs/plots/household_power.png.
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
CACHE_FILE = CACHE_DIR / "household_power.csv"
PLOT_DIR = ROOT / "docs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00235/household_power_consumption.zip"
)
N_SAMPLES = 100_000
KNOT_COUNTS = [10, 25, 50, 100, 250, 500, 1000]


def load_dataset() -> pd.DataFrame:
    if CACHE_FILE.exists():
        print(f"Loading cached dataset from {CACHE_FILE}")
        return pd.read_csv(CACHE_FILE)

    print("Downloading UCI Household Power Consumption dataset...")
    import io
    import urllib.request
    import zipfile

    with urllib.request.urlopen(DATASET_URL, timeout=60) as resp:
        raw = resp.read()

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = [n for n in zf.namelist() if n.endswith(".txt")][0]
        with zf.open(name) as f:
            df = pd.read_csv(
                f,
                sep=";",
                na_values=["?"],
                low_memory=False,
            )

    df = df.dropna(subset=["Global_active_power"])
    df = df.reset_index(drop=True)
    df["timestamp"] = np.arange(len(df), dtype=np.float64)
    df["value"] = pd.to_numeric(df["Global_active_power"], errors="coerce")
    df = df[["timestamp", "value"]].dropna()
    df.to_csv(CACHE_FILE, index=False)
    print(f"Cached to {CACHE_FILE}")
    return df


def main() -> None:
    from splinter.benchmark import knot_sweep, plot_sweep

    df = load_dataset()
    df = df.head(N_SAMPLES).copy()
    df["timestamp"] = np.arange(len(df), dtype=np.float64)
    df["value"] = df["value"].to_numpy(dtype=np.float64)

    timestamps = df["timestamp"].to_numpy()
    values = df["value"].to_numpy()

    print("\nDataset: UCI Household Power Consumption")
    print(f"Samples: {len(values):,}")
    print(f"Value range: [{values.min():.3f}, {values.max():.3f}]")

    print("\nRunning knot sweep (uniform)...")
    results_uniform = knot_sweep(timestamps, values, KNOT_COUNTS, strategy="uniform")
    results_uniform["strategy"] = "uniform"

    print("Running knot sweep (adaptive)...")
    results_adaptive = knot_sweep(timestamps, values, KNOT_COUNTS, strategy="adaptive")
    results_adaptive["strategy"] = "adaptive"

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

    plot_path = PLOT_DIR / "household_power.png"
    plot_sweep(
        results_uniform,
        title="Household Power: Compression vs Reconstruction Error (uniform)",
        save_path=str(plot_path),
    )
    print(f"\nPlot saved to {plot_path}")

    combined_path = PLOT_DIR / "household_power_comparison.png"
    _plot_comparison(results_uniform, results_adaptive, combined_path)
    print(f"Comparison plot saved to {combined_path}")


def _plot_comparison(
    df_uniform: pd.DataFrame,
    df_adaptive: pd.DataFrame,
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for ax, df, label, color in [
        (ax1, df_uniform, "Uniform", "#2196F3"),
        (ax1, df_adaptive, "Adaptive", "#4CAF50"),
    ]:
        ax.plot(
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

    fig.suptitle("UCI Household Power Consumption: Uniform vs Adaptive Knots")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt_close

    plt_close.close(fig)


if __name__ == "__main__":
    main()
