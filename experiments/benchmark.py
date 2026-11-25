
"""Monte Carlo benchmarking of A* and BP-assisted A* decoders."""

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np

from decoders import TannerGraph, AStarDecoder, HybridDecoder
from decoders.tanner_graph import set_to_bits


def sample_errors(p, num_errors, rng):
    """Sample independent error events with probability p."""

    return {
        e for e in range(1, num_errors + 1)
        if rng.random() < p
    }


def is_logical_error(true_errors, decoded_errors, L):
    """Check whether the residual error affects a logical observable."""

    residual = true_errors ^ decoded_errors

    residual_bits = set_to_bits(
        residual,
        L.shape[0],
    )

    logical_flips = (residual_bits @ L) % 2

    return bool(np.any(logical_flips))


def initialise_statistics():
    """Initialise benchmarking counters for a decoder."""

    return {
        "logical_errors": 0,
        "syndrome_failures": 0,
        "total_decode_time": 0.0,
        "total_bp_time": 0.0,
        "total_astar_time": 0.0,
        "nodes_expanded": 0,
        "nodes_generated": 0,
        "astar_calls": 0,
        "bp_converged": 0,
        "matched_nodes_expanded": 0,
        "matched_nodes_generated": 0,
        "matched_decode_time": 0.0,
    }


def benchmark(
    graph,
    L,
    decoders,
    p,
    shots=1000,
    seed=9802,
    target_bp_failures=None,
    exclude_empty=False,
):
    """Benchmark multiple decoders on identical error realisations.

    Parameters
    ----------
    graph : TannerGraph
        Tanner graph associated with the parity-check matrix.
    L : np.ndarray
        Logical observable matrix with shape (num_errors, num_logicals).
    decoders : dict
        Mapping from decoder names to decoder instances.
    p : float
        Independent physical error-event probability.
    shots : int
        Maximum number of sampled shots.
    seed : int
        Random number generator seed.
    target_bp_failures : int or None
        Optionally stop after observing this many BP non-convergences.
    exclude_empty : bool
        Exclude shots containing no physical errors.
    """

    L = np.asarray(L)

    if L.ndim != 2 or L.shape[0] != graph.num_errors:
        raise ValueError("Incorrect logical matrix dimensions.")

    if not np.all((L == 0) | (L == 1)):
        raise ValueError("L must be binary.")

    if not 0 < p <= 0.5:
        raise ValueError("p must be in (0, 0.5].")

    if shots < 1:
        raise ValueError("shots must be positive.")

    if target_bp_failures is not None:
        if target_bp_failures < 1:
            raise ValueError("target_bp_failures must be positive.")

        if "bp_astar" not in decoders:
            raise ValueError("The BP-A* baseline is required.")

    L = L.astype(np.uint8)

    rng = random.Random(seed)

    statistics = {
        name: initialise_statistics()
        for name in decoders
    }

    valid_shots = 0
    sampled_shots = 0
    matched_shots = 0

    for _ in range(shots):

        sampled_shots += 1

        # Generate a common error realisation.
        true_errors = sample_errors(
            p,
            graph.num_errors,
            rng,
        )

        if exclude_empty and not true_errors:
            continue

        syndrome = graph.syndrome_from_errors(true_errors)

        valid_shots += 1

        shot_results = {}
        shot_times = {}

        # Decode the same syndrome using every decoder.
        for name, decoder in decoders.items():

            start = time.perf_counter()

            result = decoder.decode(syndrome, p)

            elapsed = time.perf_counter() - start

            shot_results[name] = result
            shot_times[name] = elapsed

            stats = statistics[name]

            # Verify syndrome consistency before checking
            # the logical outcome.
            syndrome_valid = (
                result.success
                and np.array_equal(
                    graph.syndrome_from_errors(result.correction),
                    syndrome,
                )
            )

            if not syndrome_valid:
                stats["syndrome_failures"] += 1

            elif is_logical_error(
                true_errors,
                result.correction,
                L,
            ):
                stats["logical_errors"] += 1

            # Accumulate timing statistics.
            stats["total_decode_time"] += elapsed
            stats["total_bp_time"] += result.bp_time
            stats["total_astar_time"] += result.astar_time

            # Accumulate search statistics.
            stats["nodes_expanded"] += result.nodes_expanded
            stats["nodes_generated"] += result.nodes_generated

            stats["astar_calls"] += int(result.used_astar)
            stats["bp_converged"] += int(
                result.bp_converged is True
            )

        # Collect matched statistics on BP non-converged shots.
        if (
            "bp_astar" in shot_results
            and shot_results["bp_astar"].bp_converged is False
        ):
            matched_shots += 1

            for name, result in shot_results.items():

                stats = statistics[name]

                stats["matched_nodes_expanded"] += (
                    result.nodes_expanded
                )

                stats["matched_nodes_generated"] += (
                    result.nodes_generated
                )

                stats["matched_decode_time"] += (
                    shot_times[name]
                )

        if valid_shots % 1000 == 0:
            print(
                f"p={p:.4f} | "
                f"Shots={valid_shots} | "
                f"BP failures={matched_shots}"
            )

        if (
            target_bp_failures is not None
            and matched_shots >= target_bp_failures
        ):
            break

    if valid_shots == 0:
        raise RuntimeError("No valid shots were sampled.")

    # Calculate aggregate statistics.
    for name, stats in statistics.items():

        stats["p"] = p
        stats["seed"] = seed
        stats["sampled_shots"] = sampled_shots
        stats["shots"] = valid_shots
        stats["matched_shots"] = matched_shots
        stats["exclude_empty"] = exclude_empty

        stats["target_reached"] = (
            target_bp_failures is None
            or matched_shots >= target_bp_failures
        )

        # Treat invalid corrections as decoding failures.
        total_failures = (
            stats["logical_errors"]
            + stats["syndrome_failures"]
        )

        stats["ler"] = total_failures / valid_shots

        stats["mean_decode_time"] = (
            stats["total_decode_time"] / valid_shots
        )

        stats["mean_bp_time"] = (
            stats["total_bp_time"] / valid_shots
        )

        stats["mean_astar_time"] = (
            stats["total_astar_time"] / valid_shots
        )

        stats["mean_nodes_expanded"] = (
            stats["nodes_expanded"] / valid_shots
        )

        stats["mean_nodes_generated"] = (
            stats["nodes_generated"] / valid_shots
        )

        stats["astar_call_rate"] = (
            stats["astar_calls"] / valid_shots
        )

        stats["bp_convergence_rate"] = (
            stats["bp_converged"] / valid_shots
            if name != "astar"
            else None
        )

        stats["mean_matched_nodes_expanded"] = (
            stats["matched_nodes_expanded"] / matched_shots
            if matched_shots > 0
            else None
        )

        stats["mean_matched_nodes_generated"] = (
            stats["matched_nodes_generated"] / matched_shots
            if matched_shots > 0
            else None
        )

        stats["mean_matched_decode_time"] = (
            stats["matched_decode_time"] / matched_shots
            if matched_shots > 0
            else None
        )

    # Calculate improvement relative to standalone A*.
    if "astar" in statistics:

        baseline = statistics["astar"]

        for stats in statistics.values():

            stats["runtime_speedup"] = safe_ratio(
                baseline["mean_decode_time"],
                stats["mean_decode_time"],
            )

            stats["expansion_reduction"] = safe_ratio(
                baseline["mean_nodes_expanded"],
                stats["mean_nodes_expanded"],
            )

            stats["matched_expansion_reduction"] = safe_ratio(
                baseline["mean_matched_nodes_expanded"],
                stats["mean_matched_nodes_expanded"],
            )

            stats["matched_runtime_speedup"] = safe_ratio(
                baseline["mean_matched_decode_time"],
                stats["mean_matched_decode_time"],
            )

    return statistics


def safe_ratio(numerator, denominator):
    """Calculate a ratio without division-by-zero errors."""

    if numerator is None or denominator is None:
        return None

    if denominator == 0:
        return float("inf") if numerator > 0 else None

    return numerator / denominator


def print_results(results):
    """Print benchmark results to the terminal."""

    for name, stats in results.items():

        print(f"\nDecoder: {name}")
        print("-" * 40)

        print(f"Physical error rate: {stats['p']:.4f}")
        print(f"Shots: {stats['shots']}")
        print(f"Logical errors: {stats['logical_errors']}")
        print(f"Syndrome failures: {stats['syndrome_failures']}")
        print(f"LER: {stats['ler']:.6e}")

        print(
            f"Mean decoding time: "
            f"{stats['mean_decode_time']:.6e} s"
        )

        print(
            f"Mean expanded nodes: "
            f"{stats['mean_nodes_expanded']:.2f}"
        )

        print(f"A* calls: {stats['astar_calls']}")

        if stats["bp_convergence_rate"] is not None:
            print(
                f"BP convergence rate: "
                f"{stats['bp_convergence_rate']:.2%}"
            )

        if stats.get("runtime_speedup") is not None:
            print(
                f"Runtime speedup: "
                f"{stats['runtime_speedup']:.2f}x"
            )

        if stats.get("expansion_reduction") is not None:
            print(
                f"Node expansion reduction: "
                f"{stats['expansion_reduction']:.2f}x"
            )

        if stats["matched_shots"] > 0:

            print(
                f"Matched BP failures: "
                f"{stats['matched_shots']}"
            )

            print(
                f"Mean matched expanded nodes: "
                f"{stats['mean_matched_nodes_expanded']:.2f}"
            )

            if stats.get("matched_expansion_reduction") is not None:
                print(
                    f"Matched expansion reduction: "
                    f"{stats['matched_expansion_reduction']:.2f}x"
                )

        if not stats["target_reached"]:
            print("Warning: BP failure target was not reached.")


def save_results(results, output_path):
    """Save benchmark results as a CSV file."""

    if not results:
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output_path}")


def main():

    parser = argparse.ArgumentParser(
        description="Benchmark A* and BP-assisted A* decoders."
    )

    parser.add_argument("--H", required=True)
    parser.add_argument("--L", required=True)

    parser.add_argument(
        "--p",
        type=float,
        nargs="+",
        required=True,
    )

    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=9802)
    parser.add_argument("--bp-iters", type=int, default=50)

    parser.add_argument(
        "--stopping-rule",
        choices=["max", "res", "llr"],
        default="max",
    )

    parser.add_argument("--threshold", type=float, default=0.01)

    parser.add_argument(
        "--gate-probability",
        type=float,
        default=0.3,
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
        default="results/benchmark.csv",
    )

    args = parser.parse_args()

    H = np.loadtxt(args.H, ndmin=2)
    L = np.loadtxt(args.L, ndmin=2)

    # By default, logical operators are stored as rows.
    if not args.logical_columns:
        L = L.T

    graph = TannerGraph(H)

    decoders = {
        "astar": AStarDecoder(graph),

        "bp_astar": HybridDecoder(
            H,
            max_iter=args.bp_iters,
            stopping_rule=args.stopping_rule,
            gating=False,
        ),

        "gated_bp_astar": HybridDecoder(
            H,
            max_iter=args.bp_iters,
            stopping_rule=args.stopping_rule,
            gating=True,
            threshold=args.threshold,
            gate_probability=args.gate_probability,
        ),
    }

    all_results = []

    for p in args.p:

        results = benchmark(
            graph=graph,
            L=L,
            decoders=decoders,
            p=p,
            shots=args.shots,
            seed=args.seed,
            target_bp_failures=args.target_bp_failures,
            exclude_empty=args.exclude_empty,
        )

        print_results(results)

        for name, stats in results.items():

            all_results.append({
                "decoder": name,
                "bp_iters": args.bp_iters,
                "stopping_rule": args.stopping_rule,
                "threshold": args.threshold,
                "gate_probability": args.gate_probability,
                **stats,
            })

        save_results(all_results, args.output)


if __name__ == "__main__":
    main()
