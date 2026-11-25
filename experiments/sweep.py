
"""Hyperparameter sweep for reliability-gated BP-assisted A* decoding."""

import argparse
from itertools import product

import numpy as np

from decoders import TannerGraph, AStarDecoder, HybridDecoder
from experiments.benchmark import benchmark, save_results


def run_sweep(
    H,
    L,
    p_range,
    thresholds,
    gate_probabilities,
    shots=10000,
    max_iter=50,
    stopping_rule="max",
    seed=5798347,
    target_bp_failures=None,
    exclude_empty=False,
    output_path="results/sweep_results.csv",
):
    """Evaluate combinations of reliability-gating hyperparameters."""

    graph = TannerGraph(H)

    astar = AStarDecoder(graph)

    bp_astar = HybridDecoder(
        H,
        max_iter=max_iter,
        stopping_rule=stopping_rule,
        gating=False,
    )

    configurations = list(
        product(p_range, thresholds, gate_probabilities)
    )

    all_results = []

    for index, (p, threshold, gate_probability) in enumerate(
        configurations, start=1
    ):
        print(
            f"\nConfiguration {index}/{len(configurations)}"
        )
        print(f"Physical error rate: {p:.4f}")
        print(f"Threshold: {threshold:.3e}")
        print(f"Gate probability: {gate_probability:.4f}")

        gated_bp_astar = HybridDecoder(
            H,
            max_iter=max_iter,
            stopping_rule=stopping_rule,
            gating=True,
            threshold=threshold,
            gate_probability=gate_probability,
        )

        decoders = {
            "astar": astar,
            "bp_astar": bp_astar,
            "gated_bp_astar": gated_bp_astar,
        }

        results = benchmark(
            graph=graph,
            L=L,
            decoders=decoders,
            p=p,
            shots=shots,
            seed=seed,
            target_bp_failures=target_bp_failures,
            exclude_empty=exclude_empty,
        )

        for name, stats in results.items():

            all_results.append({
                "decoder": name,
                "threshold": threshold,
                "gate_probability": gate_probability,
                "bp_iters": max_iter,
                "stopping_rule": stopping_rule,
                **stats,
            })

            print(
                f"{name}: "
                f"LER={stats['ler']:.6e} | "
                f"Mean expansions="
                f"{stats['mean_nodes_expanded']:.2f}"
            )

        # Save intermediate results after each configuration.
        save_results(all_results, output_path)

    return all_results


def main():

    parser = argparse.ArgumentParser(
        description="Sweep reliability-gating hyperparameters."
    )

    parser.add_argument("--H", required=True)
    parser.add_argument("--L", required=True)

    parser.add_argument(
        "--p",
        type=float,
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.01],
    )

    parser.add_argument(
        "--gate-probabilities",
        type=float,
        nargs="+",
        default=[0.3, 0.35],
    )

    parser.add_argument(
        "--shots",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--bp-iters",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--stopping-rule",
        choices=["max", "res", "llr"],
        default="max",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=5798347,
    )

    parser.add_argument(
        "--target-bp-failures",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--exclude-empty",
        action="store_true",
    )

    parser.add_argument(
        "--logical-columns",
        action="store_true",
        help="Logical operators are stored as columns in L.",
    )

    parser.add_argument(
        "--output",
        default="results/sweep_results.csv",
    )

    args = parser.parse_args()

    H = np.loadtxt(args.H, ndmin=2)
    L = np.loadtxt(args.L, ndmin=2)

    if not args.logical_columns:
        L = L.T

    run_sweep(
        H=H,
        L=L,
        p_range=args.p,
        thresholds=args.thresholds,
        gate_probabilities=args.gate_probabilities,
        shots=args.shots,
        max_iter=args.bp_iters,
        stopping_rule=args.stopping_rule,
        seed=args.seed,
        target_bp_failures=args.target_bp_failures,
        exclude_empty=args.exclude_empty,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
