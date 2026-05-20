"""Splinter: lossy time-series compression via cubic spline interpolation."""

from splinter.compressor import SplinterCompressor
from splinter.io import SplHeader, read_spl, write_spl

__version__ = "0.1.0"
__all__ = ["SplinterCompressor", "SplHeader", "read_spl", "write_spl"]
