"""Benchmarking metrics and sweep utilities for Splinter."""

from __future__ import annotations

import gzip
import io

import numpy as np
import pandas as pd

from splinter.compressor import SplinterCompressor
from splinter.io import SplHeader, write_spl


def rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Root mean squared error between two arrays.

    Args:
        original: Ground-truth values.
        reconstructed: Estimated values.

    Returns:
        RMSE as a float.
    """
    return float(np.sqrt(np.mean((original - reconstructed) ** 2)))


def mae(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Mean absolute error between two arrays.

    Args:
        original: Ground-truth values.
        reconstructed: Estimated values.

    Returns:
        MAE as a float.
    """
    return float(np.mean(np.abs(original - reconstructed)))


def max_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Maximum absolute error between two arrays.

    Args:
        original: Ground-truth values.
        reconstructed: Estimated values.

    Returns:
        Max absolute error as a float.
    """
    return float(np.max(np.abs(original - reconstructed)))


def compression_ratio(original_bytes: int, compressed_bytes: int) -> float:
    """Ratio of original size to compressed size.

    Args:
        original_bytes: Byte count of the raw signal.
        compressed_bytes: Byte count of the compressed representation.

    Returns:
        Compression ratio. Values above 1 mean space was saved.
    """
    return original_bytes / compressed_bytes


def gzip_baseline_size(values: np.ndarray) -> int:
    """Estimate gzip-compressed size of the raw float64 value array.

    Args:
        values: 1-D value array.

    Returns:
        Compressed byte count.
    """
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9) as f:
        f.write(values.astype(np.float64).tobytes())
    return buf.tell()


def _spl_size(
    timestamps: np.ndarray,
    values: np.ndarray,
    n_knots: int,
    strategy: str,
) -> int:
    """Return the byte size of the .spl blob for the given parameters."""
    import tempfile
    from pathlib import Path

    comp = SplinterCompressor(n_knots=n_knots, strategy=strategy)
    comp.fit(timestamps, values)

    header = SplHeader(
        n_knots=len(comp.knot_timestamps),
        n_samples=comp.original_n,
        t_start=comp.t_start,
        t_end=comp.t_end,
        strategy_flag=comp.strategy_flag,
    )
    with tempfile.NamedTemporaryFile(suffix=".spl", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    write_spl(tmp_path, header, comp.knot_timestamps, comp.knot_values)
    size = tmp_path.stat().st_size
    tmp_path.unlink(missing_ok=True)
    return size


def knot_sweep(
    timestamps: np.ndarray,
    values: np.ndarray,
    knot_counts: list[int],
    strategy: str = "uniform",
) -> pd.DataFrame:
    """Run compression across multiple knot counts and collect metrics.

    Args:
        timestamps: 1-D time array.
        values: 1-D value array.
        knot_counts: List of knot counts to evaluate.
        strategy: Knot selection strategy name.

    Returns:
        DataFrame with columns: knots, compressed_bytes, original_bytes,
        ratio_vs_raw, ratio_vs_gzip, rmse, mae, max_error.
    """
    original_bytes = len(values) * 8
    gz_bytes = gzip_baseline_size(values)

    rows = []
    for k in knot_counts:
        comp = SplinterCompressor(n_knots=k, strategy=strategy)
        reconstructed = comp.fit_transform(timestamps, values)

        compressed_bytes = _spl_size(timestamps, values, k, strategy)

        rows.append(
            {
                "knots": k,
                "compressed_bytes": compressed_bytes,
                "original_bytes": original_bytes,
                "ratio_vs_raw": compression_ratio(original_bytes, compressed_bytes),
                "ratio_vs_gzip": compression_ratio(gz_bytes, compressed_bytes),
                "rmse": rmse(values, reconstructed),
                "mae": mae(values, reconstructed),
                "max_error": max_error(values, reconstructed),
            }
        )

    return pd.DataFrame(rows)


def plot_sweep(
    df: pd.DataFrame,
    title: str = "Splinter: Compression vs Reconstruction Error",
    save_path: str | None = None,
) -> None:
    """Generate a dual-axis plot of compression ratio vs RMSE over knot count.

    Args:
        df: Output of knot_sweep().
        title: Plot title.
        save_path: If provided, saves the figure to this path instead of showing it.
    """
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(10, 5))

    color_ratio = "#2196F3"
    color_rmse = "#F44336"

    ax1.set_xlabel("Number of Knots")
    ax1.set_ylabel("Compression Ratio (vs raw)", color=color_ratio)
    ax1.plot(
        df["knots"],
        df["ratio_vs_raw"],
        color=color_ratio,
        marker="o",
        linewidth=2,
        label="Ratio vs raw",
    )
    ax1.plot(
        df["knots"],
        df["ratio_vs_gzip"],
        color=color_ratio,
        marker="s",
        linewidth=2,
        linestyle="--",
        label="Ratio vs gzip",
    )
    ax1.tick_params(axis="y", labelcolor=color_ratio)
    ax1.axhline(y=1.0, color="gray", linestyle=":", linewidth=1, alpha=0.6)

    ax2 = ax1.twinx()
    ax2.set_ylabel("RMSE", color=color_rmse)
    ax2.plot(
        df["knots"],
        df["rmse"],
        color=color_rmse,
        marker="^",
        linewidth=2,
        label="RMSE",
    )
    ax2.tick_params(axis="y", labelcolor=color_rmse)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    ax1.set_title(title)
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
