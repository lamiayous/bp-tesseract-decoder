
"""Generate figures from decoder benchmarking results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DECODER_STYLES = {
    "astar": {
        "label": "A*",
        "color": "tab:blue",
        "marker": "o",
        "linestyle": "-",
    },
    "bp_astar": {
        "label": "BP-A*",
        "color": "tab:orange",
        "marker": "s",
        "linestyle": "--",
    },
    "gated_bp_astar": {
        "label": "Gated BP-A*",
        "color": "tab:green",
        "marker": "^",
        "linestyle": "-.",
    },
}


METRICS = {
    "ler": (
        "Logical error rate",
        "log",
    ),
    "mean_decode_time": (
        "Mean decoding time (s)",
        "log",
    ),
    "mean_nodes_expanded": (
        "Mean expanded nodes",
        "log",
    ),
    "mean_matched_nodes_expanded": (
        "Mean expanded nodes (BP non-converged)",
        "log",
    ),
    "runtime_speedup": (
        "Runtime speedup",
        "linear",
    ),
    "expansion_reduction": (
        "Node expansion reduction",
        "linear",
    ),
    "matched_expansion_reduction": (
        "Node expansion reduction (BP non-converged)",
        "linear",
    ),
    "matched_runtime_speedup": (
        "Runtime speedup (BP non-converged)",
        "linear",
    ),
    "bp_convergence_rate": (
        "BP convergence rate",
        "linear",
    ),
}


def configure_style():
    """Configure consistent figure formatting."""

    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "figure.figsize": (6.5, 4.5),
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def plot_metric(df, metric, output_dir, show=False):
    """Plot a benchmarking metric against physical error rate."""

    if metric not in df.columns:
        print(f"Skipping unavailable metric: {metric}")
        return

    ylabel, scale = METRICS[metric]

    fig, ax = plt.subplots()

    plotted = False

    for decoder, group in df.groupby("decoder", sort=False):

        group = group.sort_values("p")

        x = group["p"].to_numpy(dtype=float)
        y = group[metric].to_numpy(dtype=float)

        # Exclude missing or infinite values.
        valid = np.isfinite(x) & np.isfinite(y)

        # Zero and negative values cannot be plotted
        # on a logarithmic axis.
        if scale == "log":
            valid &= y > 0

        if not np.any(valid):
            continue

        style = DECODER_STYLES.get(
            decoder,
            {"label": decoder, "marker": "o"},
        )

        # NaN preserves gaps at unavailable data points.
        y = np.where(valid, y, np.nan)

        ax.plot(x, y, **style)

        plotted = True

    if not plotted:
        plt.close(fig)
        print(f"No valid data for metric: {metric}")
        return

    ax.set_xlabel("Physical error rate, $p$")
    ax.set_ylabel(ylabel)
    ax.set_yscale(scale)

    ax.grid(
        True,
        which="both",
        alpha=0.3,
        linestyle="--",
    )

    if "speedup" in metric or "reduction" in metric:
        ax.axhline(
            y=1,
            color="gray",
            linestyle=":",
            linewidth=1,
        )

    ax.legend()
    fig.tight_layout()

    # Save both raster and vector formats.
    fig.savefig(
        output_dir / f"{metric}.png",
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir / f"{metric}.pdf",
        bbox_inches="tight",
    )

    print(f"Saved: {metric}")

    if show:
        plt.show()

    plt.close(fig)


def plot_sweep(
    df,
    metric,
    output_dir,
    show=False,
):
    """Compare gating hyperparameters at each physical error rate."""

    gated = df[df["decoder"] == "gated_bp_astar"]

    if gated.empty:
        return

    if metric not in gated.columns:
        return

    ylabel, scale = METRICS[metric]

    for p, group in gated.groupby("p"):

        fig, ax = plt.subplots()

        plotted = False

        for threshold, subset in group.groupby("threshold"):

            subset = subset.sort_values("gate_probability")

            x = subset["gate_probability"].to_numpy(dtype=float)
            y = subset[metric].to_numpy(dtype=float)

            valid = np.isfinite(x) & np.isfinite(y)

            if scale == "log":
                valid &= y > 0

            if not np.any(valid):
                continue

            ax.plot(
                x,
                np.where(valid, y, np.nan),
                marker="o",
                label=f"Threshold = {threshold:g}",
            )

            plotted = True

        if not plotted:
            plt.close(fig)
            continue

        ax.set_xlabel("Fallback probability, $p_{gate}$")
        ax.set_ylabel(ylabel)
        ax.set_title(f"$p = {p:g}$")
        ax.set_yscale(scale)

        ax.grid(
            True,
            which="both",
            alpha=0.3,
            linestyle="--",
        )

        ax.legend()
        fig.tight_layout()

        filename = f"sweep_{metric}_p{p:g}"

        fig.savefig(
            output_dir / f"{filename}.png",
            bbox_inches="tight",
        )

        fig.savefig(
            output_dir / f"{filename}.pdf",
            bbox_inches="tight",
        )

        print(f"Saved: {filename}")

        if show:
            plt.show()

        plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description="Plot decoder benchmarking results."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to benchmark or sweep CSV file.",
    )

    parser.add_argument(
        "--output-dir",
        default="results/figures",
    )

    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=list(METRICS),
        default=list(METRICS),
    )

    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Plot hyperparameter sweep results.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively.",
    )

    args = parser.parse_args()

    configure_style()

    df = pd.read_csv(args.input)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.sweep:

        required = {
            "decoder",
            "p",
            "threshold",
            "gate_probability",
        }

        if not required.issubset(df.columns):
            raise ValueError("Missing sweep configuration columns.")

        for metric in args.metrics:
            plot_sweep(
                df,
                metric,
                output_dir,
                show=args.show,
            )

    else:

        if df.duplicated(["decoder", "p"]).any():
            raise ValueError(
                "Multiple configurations found for the same "
                "decoder and physical error rate. "
                "Use --sweep for hyperparameter sweep results."
            )

        for metric in args.metrics:
            plot_metric(
                df,
                metric,
                output_dir,
                show=args.show,
            )


if __name__ == "__main__":
    main()
