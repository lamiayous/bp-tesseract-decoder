
"""Tesseract-inspired A* search-based decoder.

Reference:
    Tesseract: A Search-Based Decoder for Quantum Error Correction.
"""

import math
import time
from heapq import heappop, heappush
from itertools import count

import numpy as np

from .tanner_graph import TannerGraph, bits_to_set
from .results import DecoderResult


def probability_to_weights(probabilities, num_errors):
    """Convert error probabilities into log-likelihood weights."""

    p = np.asarray(probabilities, dtype=np.float64)

    # Uniform error probability.
    if p.ndim == 0:
        p = np.full(num_errors, float(p))

    # Individual error probabilities.
    if p.shape != (num_errors,):
        raise ValueError("Expected one probability per error.")

    if not np.all((p > 0) & (p <= 0.5)):
        raise ValueError("Probabilities must be in (0, 0.5].")

    weights = np.log1p(-p) - np.log(p)
    return dict(enumerate(weights, start=1))


def detector_cost(graph, remaining, weights, forbidden):
    """Estimate the remaining cost of satisfying the syndrome."""

    total_cost = 0.0
    for d in remaining:
        min_cost = math.inf

        for e in graph.detector_to_errors[d]:
            if e in forbidden:
                continue

            overlap = remaining & graph.error_to_detectors[e]

            if not overlap:
                continue

            cost = weights[e] / len(overlap)
            min_cost = min(min_cost, cost)

        if min_cost == math.inf:
            return math.inf

        total_cost += min_cost

    return total_cost


def precedence_pruning(graph, forbidden, remaining, last_error):
    """Exclude lower-precedence errors from subsequent expansions."""

    if not remaining:
        return forbidden

    d_min = min(remaining)
    candidates = graph.detector_to_errors[d_min]

    if last_error not in candidates:
        return forbidden

    skipped = {
        e for e in candidates
        if e < last_error
    }

    return forbidden | skipped


class AStarDecoder:
    """A* decoder with optional precedence pruning."""

    def __init__(self, graph: TannerGraph):
        self.graph = graph

    def decode(self, syndrome, probabilities):
        """Decode a syndrome using pruned A* search."""

        return self._search(
            syndrome,
            probabilities,
            pruning=True,
        )

    def decode_unpruned(self, syndrome, probabilities):
        """Decode a syndrome using unpruned A* search."""

        return self._search(
            syndrome,
            probabilities,
            pruning=False,
        )

    def _search(self, syndrome, probabilities, pruning):
        start_time = time.perf_counter()

        syndrome = np.asarray(syndrome)

        if syndrome.shape != (self.graph.num_detectors,):
            raise ValueError("Incorrect syndrome dimensions.")

        if not np.all((syndrome == 0) | (syndrome == 1)):
            raise ValueError("Syndrome must be binary.")

        weights = probability_to_weights(
            probabilities,
            self.graph.num_errors,
        )

        # Initial search state.
        errors = frozenset()
        forbidden = frozenset()
        remaining = frozenset(bits_to_set(syndrome))

        start_g = 0.0

        start_h = detector_cost(
            self.graph,
            remaining,
            weights,
            forbidden,
        )

        nodes_expanded = 0
        nodes_generated = 0

        # Priority queue with deterministic tie-breaking.
        open_list = []
        counter = count()

        heappush(
            open_list,
            (
                start_g + start_h,
                start_g,
                next(counter),
                errors,
                forbidden,
                remaining,
            ),
        )

        best_g = {
            (errors, forbidden): start_g
        }

        while open_list:
            _, g, _, errors, forbidden, remaining = heappop(
                open_list
            )

            state = (errors, forbidden)

            # Skip outdated search states.
            if g > best_g.get(state, math.inf):
                continue

            nodes_expanded += 1

            # Goal: all detectors are satisfied.
            if not remaining:
                return DecoderResult(
                    correction=set(errors),
                    success=True,
                    cost=g,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    used_astar=True,
                    astar_time=time.perf_counter() - start_time,
                )

            # Determine candidate errors.
            if pruning:
                d_min = min(remaining)

                candidates = sorted(
                    self.graph.detector_to_errors[d_min]
                )
            else:
                candidates = range(
                    1, self.graph.num_errors + 1
                )

            for e in candidates:
                if e in errors or e in forbidden:
                    continue

                new_errors = errors | {e}
                new_g = g + weights[e]

                # Update the residual syndrome incrementally.
                new_remaining = (
                    remaining ^ self.graph.error_to_detectors[e]
                )

                if pruning:
                    new_forbidden = precedence_pruning(
                        self.graph,
                        forbidden,
                        remaining,
                        e,
                    )
                else:
                    new_forbidden = forbidden

                new_state = (
                    new_errors,
                    new_forbidden,
                )

                # Skip states already reached at a lower cost.
                if new_g >= best_g.get(new_state, math.inf):
                    continue

                new_h = detector_cost(
                    self.graph,
                    new_remaining,
                    weights,
                    new_forbidden,
                )

                # Discard states that cannot satisfy the syndrome.
                if math.isinf(new_h):
                    continue

                best_g[new_state] = new_g

                heappush(
                    open_list,
                    (
                        new_g + new_h,
                        new_g,
                        next(counter),
                        new_errors,
                        new_forbidden,
                        new_remaining,
                    ),
                )

                nodes_generated += 1

        # No valid correction found.
        return DecoderResult(
            correction=set(),
            success=False,
            cost=math.inf,
            nodes_expanded=nodes_expanded,
            nodes_generated=nodes_generated,
            used_astar=True,
            astar_time=time.perf_counter() - start_time,
        )
