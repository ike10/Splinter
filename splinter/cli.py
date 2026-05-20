"""Click-based CLI for Splinter time-series compression."""

from __future__ import annotations

from pathlib import Path

import click
import numpy as np
import pandas as pd


@click.group()
def main() -> None:
    """Splinter: lossy time-series compression using cubic spline interpolation."""


@main.command()
@click.argument("input_csv", metavar="INPUT.csv", type=click.Path(exists=True))
@click.argument("output_spl", metavar="OUTPUT.spl", type=click.Path())
@click.option("--knots", default=100, show_default=True, help="Number of knot points.")
@click.option("--column", default="value", show_default=True, help="Value column name.")
@click.option(
    "--time-column", default="timestamp", show_default=True, help="Time column name."
)
@click.option(
    "--strategy",
    default="uniform",
    show_default=True,
    type=click.Choice(["uniform", "adaptive", "error_bounded"]),
    help="Knot selection strategy.",
)
@click.option(
    "--gzip", "use_gzip", is_flag=True, default=False, help="Gzip the output."
)
def compress(
    input_csv: str,
    output_spl: str,
    knots: int,
    column: str,
    time_column: str,
    strategy: str,
    use_gzip: bool,
) -> None:
    """Compress INPUT.csv to OUTPUT.spl using spline interpolation."""
    from splinter.compressor import SplinterCompressor
    from splinter.io import SplHeader, write_spl

    df = pd.read_csv(input_csv)
    if time_column not in df.columns:
        raise click.ClickException(
            f"Time column '{time_column}' not found. Available: {list(df.columns)}"
        )
    if column not in df.columns:
        raise click.ClickException(
            f"Value column '{column}' not found. Available: {list(df.columns)}"
        )

    timestamps = df[time_column].to_numpy(dtype=np.float64)
    values = df[column].to_numpy(dtype=np.float64)

    comp = SplinterCompressor(n_knots=knots, strategy=strategy)
    comp.fit(timestamps, values)

    header = SplHeader(
        n_knots=len(comp.knot_timestamps),
        n_samples=comp.original_n,
        t_start=comp.t_start,
        t_end=comp.t_end,
        strategy_flag=comp.strategy_flag,
    )
    write_spl(
        output_spl, header, comp.knot_timestamps, comp.knot_values, use_gzip=use_gzip
    )

    original_bytes = len(values) * 8
    compressed_bytes = Path(output_spl).stat().st_size
    ratio = original_bytes / compressed_bytes

    click.echo(f"Compressed:  {input_csv}")
    click.echo(f"Output:      {output_spl}")
    click.echo(f"Samples:     {len(values):,}")
    click.echo(f"Knots:       {len(comp.knot_timestamps):,} ({strategy})")
    click.echo(f"Original:    {original_bytes:,} bytes")
    click.echo(f"Compressed:  {compressed_bytes:,} bytes")
    click.echo(f"Ratio:       {ratio:.2f}x")


@main.command()
@click.argument("input_spl", metavar="INPUT.spl", type=click.Path(exists=True))
@click.argument("output_csv", metavar="OUTPUT.csv", type=click.Path())
def decompress(input_spl: str, output_csv: str) -> None:
    """Decompress INPUT.spl to OUTPUT.csv."""
    from scipy.interpolate import CubicSpline

    from splinter.io import read_spl

    header, knots_t, knots_y = read_spl(input_spl)
    cs = CubicSpline(knots_t, knots_y)
    timestamps = np.linspace(header.t_start, header.t_end, header.n_samples)
    values = cs(timestamps)

    df = pd.DataFrame({"timestamp": timestamps, "value": values})
    df.to_csv(output_csv, index=False)

    click.echo(f"Decompressed: {input_spl}")
    click.echo(f"Output:       {output_csv}")
    click.echo(f"Samples:      {header.n_samples:,}")
    click.echo(f"Knots:        {header.n_knots:,}")
    click.echo(f"Time range:   [{header.t_start:.4f}, {header.t_end:.4f}]")


@main.command()
@click.argument("input_csv", metavar="INPUT.csv", type=click.Path(exists=True))
@click.option("--output", default=None, help="Save report to this Markdown file.")
@click.option(
    "--knot-sweep",
    "knot_sweep_str",
    default="10,50,100,500,1000",
    show_default=True,
    help="Comma-separated knot counts to sweep.",
)
@click.option("--column", default="value", show_default=True, help="Value column name.")
@click.option(
    "--time-column", default="timestamp", show_default=True, help="Time column name."
)
@click.option(
    "--strategy",
    default="uniform",
    show_default=True,
    type=click.Choice(["uniform", "adaptive", "error_bounded"]),
)
def benchmark(
    input_csv: str,
    output: str | None,
    knot_sweep_str: str,
    column: str,
    time_column: str,
    strategy: str,
) -> None:
    """Run a knot sweep benchmark on INPUT.csv and print results."""
    from splinter.benchmark import knot_sweep

    df = pd.read_csv(input_csv)
    timestamps = df[time_column].to_numpy(dtype=np.float64)
    values = df[column].to_numpy(dtype=np.float64)

    knot_counts = [int(x.strip()) for x in knot_sweep_str.split(",")]
    results = knot_sweep(timestamps, values, knot_counts, strategy=strategy)

    click.echo("\nBenchmark Results:")
    click.echo(results.to_string(index=False, float_format="{:.4f}".format))

    if output:
        with open(output, "w") as f:
            f.write("# Splinter Benchmark Report\n\n")
            f.write(f"Dataset: {input_csv}\n")
            f.write(f"Strategy: {strategy}\n\n")
            f.write(results.to_markdown(index=False, floatfmt=".4f"))
            f.write("\n")
        click.echo(f"\nReport saved to {output}")


@main.command()
@click.argument("input_spl", metavar="INPUT.spl", type=click.Path(exists=True))
@click.option(
    "--original",
    "original_csv",
    default=None,
    type=click.Path(exists=True),
    help="Original CSV to overlay.",
)
@click.option("--save", "save_path", default=None, help="Save plot to this path.")
@click.option("--column", default="value", show_default=True, help="Value column name.")
@click.option(
    "--time-column", default="timestamp", show_default=True, help="Time column name."
)
def plot(
    input_spl: str,
    original_csv: str | None,
    save_path: str | None,
    column: str,
    time_column: str,
) -> None:
    """Plot the reconstructed signal from INPUT.spl, optionally with the original."""
    import matplotlib

    if save_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import CubicSpline

    from splinter.io import read_spl

    header, knots_t, knots_y = read_spl(input_spl)
    cs = CubicSpline(knots_t, knots_y)
    timestamps = np.linspace(header.t_start, header.t_end, header.n_samples)
    values = cs(timestamps)

    fig, ax = plt.subplots(figsize=(12, 4))

    if original_csv:
        orig_df = pd.read_csv(original_csv)
        ax.plot(
            orig_df[time_column],
            orig_df[column],
            label="Original",
            alpha=0.6,
            linewidth=1,
        )

    ax.plot(timestamps, values, label="Reconstructed", linewidth=1.5, color="tomato")
    ax.scatter(knots_t, knots_y, s=20, color="black", zorder=5, label="Knots")
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.set_title(f"Splinter Reconstruction ({header.n_knots} knots)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        click.echo(f"Plot saved to {save_path}")
        plt.close(fig)
    else:
        plt.show()
