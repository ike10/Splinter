"""Run all Splinter benchmarks and produce a combined summary report."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = ROOT / "examples"
REPORT_PATH = ROOT / "docs" / "benchmark_summary.md"


def run_example(name: str) -> int:
    script = EXAMPLES_DIR / name
    print(f"\n{'=' * 60}")
    print(f"Running {name}")
    print("=" * 60)
    result = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
    return result.returncode


def main() -> None:
    examples = [
        "01_household_power.py",
        "02_air_quality.py",
        "03_ecg_signal.py",
    ]

    failed = []
    for ex in examples:
        rc = run_example(ex)
        if rc != 0:
            failed.append(ex)

    print(f"\n{'=' * 60}")
    if failed:
        print(f"FAILED: {failed}")
        sys.exit(1)
    else:
        print("All benchmarks completed successfully.")
        print(f"Plots saved to {ROOT / 'docs' / 'plots'}")


if __name__ == "__main__":
    main()
