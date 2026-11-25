
"""Two-stage BP-assisted A* decoding with reliability gating."""

import numpy as np

from .tanner_graph import TannerGraph, bits_to_set
from .astar import AStarDecoder
from .bp import BeliefPropagationDecoder
from .results import DecoderResult


def reliability_gating(
    p_error: np.ndarray,
    probability_history: np.ndarray,
    threshold: float,
    gate_probability: float,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct reliability-gated probabilities for residual A* search."""

    if probability_history is None:
        raise ValueError(
            "Reliability gating requires BP probability history."
        )

    history = np.atleast_2d(
        np.asarray(probability_history, dtype=np.float64)
    )

    p_error = np.asarray(p_error, dtype=np.float64)

    if history.size == 0 or history.shape[1] != p_error.size:
        raise ValueError("Invalid BP probability history dimensions.")

    if not np.all(np.isfinite(history)):
        raise ValueError("BP probability history contains invalid values.")

    # Probability of flipping the BP hard decision.
    p_bp = np.minimum(p_error, 1.0 - p_error)

    # Count crossings of the probability threshold of 0.5.
    above = history > 0.5

    crossings = np.sum(
        above[1:] != above[:-1],
        axis=0,
    )

    # Mean absolute probability change between iterations.
    if history.shape[0] < 2:
        mean_step = np.zeros(history.shape[1], dtype=np.float64)
    else:
        mean_step = np.mean(
            np.abs(np.diff(history, axis=0)),
            axis=0,
        )

    # Combined confidence and stability metric.
    stability_metric = p_bp * mean_step

    # Identify stable and confident BP estimates.
    gate = (
        (stability_metric < threshold)
        & (crossings == 0)
        & (p_bp < gate_probability)
    )

    # Retain reliable probabilities and replace unreliable ones.
    probabilities = np.where(
        gate,
        p_bp,
        gate_probability,
    )

    probabilities = np.clip(
        probabilities,
        eps,
        0.5 - eps,
    )

    return probabilities, gate


class HybridDecoder:
    """Two-stage BP-assisted A* decoder with optional reliability gating."""

    def __init__(
        self,
        H: np.ndarray,
        max_iter: int = 50,
        stopping_rule: str = "max",
        gating: bool = False,
        threshold: float = 0.01,
        gate_probability: float = 0.3,
    ):
        if max_iter < 1:
            raise ValueError("max_iter must be positive.")

        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be positive and finite.")

        if not 0 < gate_probability < 0.5:
            raise ValueError(
                "gate_probability must be in (0, 0.5)."
            )

        self.graph = TannerGraph(H)

        self.bp = BeliefPropagationDecoder(self.graph.H)
        self.astar = AStarDecoder(self.graph)

        self.max_iter = max_iter
        self.stopping_rule = stopping_rule

        self.gating = gating
        self.threshold = threshold
        self.gate_probability = gate_probability

    def decode(self, syndrome, p: float) -> DecoderResult:
        """Decode a syndrome using BP followed by residual A* search."""

        import time

        # Stage 1: belief propagation.
        start_bp = time.perf_counter()

        bp_result = self.bp.decode(
            syndrome,
            p,
            max_iter=self.max_iter,
            stopping_rule=self.stopping_rule,
        )

        bp_time = time.perf_counter() - start_bp

        initial_errors = bits_to_set(bp_result.correction)

        # If BP satisfies the syndrome, A* is not required.
        if bp_result.converged:
            return DecoderResult(
                correction=initial_errors,
                success=True,
                bp_converged=True,
                used_astar=False,
                bp_time=bp_time,
            )

        if not np.all(np.isfinite(bp_result.p_error)):
            raise ValueError("BP returned invalid error probabilities.")

        gate_mask = None

        # Construct probabilities for residual decoding.
        if self.gating:
            probabilities, gate_mask = reliability_gating(
                p_error=bp_result.p_error,
                probability_history=bp_result.probability_history,
                threshold=self.threshold,
                gate_probability=self.gate_probability,
            )

        else:
            q = bp_result.p_error

            probabilities = np.clip(
                np.minimum(q, 1.0 - q),
                1e-6,
                0.5,
            )

        # Stage 2: A* search on the residual syndrome.
        astar_result = self.astar.decode(
            bp_result.residual,
            probabilities,
        )

        # Combine BP and residual A* corrections.
        correction = initial_errors ^ astar_result.correction

        # Verify consistency with the original syndrome.
        success = astar_result.success and np.array_equal(
            self.graph.syndrome_from_errors(correction),
            syndrome,
        )

        return DecoderResult(
            correction=correction,
            success=success,
            cost=astar_result.cost,
            nodes_expanded=astar_result.nodes_expanded,
            nodes_generated=astar_result.nodes_generated,
            bp_converged=False,
            used_astar=True,
            bp_time=bp_time,
            astar_time=astar_result.astar_time,
            gate_mask=gate_mask,
        )
