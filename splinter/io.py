"""Binary .spl file format for Splinter compressed time-series."""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"SPLNTR01"

HEADER_FORMAT = "<8sIQddb3s"
HEADER_SIZE = 40


@dataclass
class SplHeader:
    """Parsed header from a .spl file.

    Attributes:
        n_knots: Number of knot points stored.
        n_samples: Original sample count in the signal.
        t_start: Start of the original time range.
        t_end: End of the original time range.
        strategy_flag: Integer encoding the knot selection strategy used.
    """

    n_knots: int
    n_samples: int
    t_start: float
    t_end: float
    strategy_flag: int


def write_spl(
    path: str | Path,
    header: SplHeader,
    knots_t: np.ndarray,
    knots_y: np.ndarray,
    use_gzip: bool = False,
) -> None:
    """Write a compressed .spl file.

    Args:
        path: Destination file path.
        header: Metadata describing the compressed signal.
        knots_t: 1-D float64 array of knot timestamps.
        knots_y: 1-D float64 array of knot values.
        use_gzip: If True, the file is additionally gzip-compressed.

    Raises:
        ValueError: If knots_t and knots_y lengths do not match header.n_knots.
    """
    if len(knots_t) != header.n_knots or len(knots_y) != header.n_knots:
        raise ValueError("knots_t and knots_y length must equal header.n_knots")

    header_bytes = struct.pack(
        HEADER_FORMAT,
        MAGIC,
        header.n_knots,
        header.n_samples,
        header.t_start,
        header.t_end,
        header.strategy_flag,
        b"\x00\x00\x00",
    )

    knot_bytes = (
        knots_t.astype(np.float64).tobytes() + knots_y.astype(np.float64).tobytes()
    )
    payload = header_bytes + knot_bytes

    path = Path(path)
    if use_gzip:
        with gzip.open(path, "wb") as f:
            f.write(payload)
    else:
        path.write_bytes(payload)


def read_spl(
    path: str | Path,
) -> tuple[SplHeader, np.ndarray, np.ndarray]:
    """Read a compressed .spl file.

    Args:
        path: Path to the .spl file. Auto-detects gzip compression.

    Returns:
        A tuple of (header, knots_t, knots_y) where knots_t and knots_y are
        float64 numpy arrays.

    Raises:
        ValueError: If the file magic bytes are invalid.
    """
    path = Path(path)

    try:
        with gzip.open(path, "rb") as f:
            payload = f.read()
    except (gzip.BadGzipFile, OSError):
        payload = path.read_bytes()

    magic = payload[:8]
    if magic != MAGIC:
        raise ValueError(f"Not a valid .spl file (bad magic: {magic!r})")

    (
        _magic,
        n_knots,
        n_samples,
        t_start,
        t_end,
        strategy_flag,
        _reserved,
    ) = struct.unpack(HEADER_FORMAT, payload[:HEADER_SIZE])

    header = SplHeader(
        n_knots=n_knots,
        n_samples=n_samples,
        t_start=t_start,
        t_end=t_end,
        strategy_flag=strategy_flag,
    )

    knot_data = payload[HEADER_SIZE:]
    knot_bytes = n_knots * 8
    knots_t = np.frombuffer(knot_data[:knot_bytes], dtype=np.float64).copy()
    knots_y = np.frombuffer(
        knot_data[knot_bytes : knot_bytes * 2], dtype=np.float64
    ).copy()

    return header, knots_t, knots_y
