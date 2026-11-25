
"""Belief propagation decoder using the modified LDPC library."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from ldpc.bp_decoder import BpDecoder


@dataclass
class BPResult:
    """Output of the belief propagation decoder."""

    correction: np.ndarray
    llr: np.ndarray
    p_error: np.ndarray
    converged: bool
    residual: np.ndarray
    iterations: int
    probability_history: np.ndarray | None = None

    @property
    def p_correct(self) -> np.ndarray:
        return 1.0 - self.p_error

    @property
    def reliability(self) -> np.ndarray:
        return np.maximum(self.p_error, self.p_correct)

    @property
    def residual_weight(self) -> int:
        return int(np.count_nonzero(self.residual))


class BeliefPropagationDecoder:
    """Serial belief propagation decoder with LLR history collection."""

    def __init__(self, H: np.ndarray):
        H = np.asarray(H)

        if H.ndim != 2:
            raise ValueError("H must be a two-dimensional matrix.")

        if not np.all((H == 0) | (H == 1)):
            raise ValueError("H must be a binary matrix.")

        self.H = H.astype(np.uint8)
        self.num_detectors, self.num_errors = self.H.shape

    def decode(
        self,
        syndrome,
        p: float,
        max_iter: int = 50,
        stopping_rule: str = "max",
    ) -> BPResult:
        """Decode a syndrome using belief propagation."""

        syndrome = np.asarray(syndrome)

        if syndrome.shape != (self.num_detectors,):
            raise ValueError("Incorrect syndrome dimensions.")

        if not np.all((syndrome == 0) | (syndrome == 1)):
            raise ValueError("Syndrome must be binary.")

        if not 0 < p <= 0.5:
            raise ValueError("Error probability must be in (0, 0.5].")

        if max_iter < 1:
            raise ValueError("max_iter must be positive.")

        if stopping_rule not in {"max", "res", "llr"}:
            raise ValueError(
                f"Unsupported stopping rule: {stopping_rule}"
            )

        syndrome = syndrome.astype(np.uint8)

        # Initialise the modified LDPC decoder.
        decoder = BpDecoder(
            pcm=self.H,
            error_rate=float(p),
            bp_method="product_sum",
            ms_scaling_factor=1,
            schedule="serial",
            max_iter=max_iter,
            input_vector_type="syndrome",
            bp_stopping_rule=stopping_rule,
        )

        # Compute the BP hard decision.
        correction = np.array(
            decoder.decode(syndrome),
            dtype=np.uint8,
        )

        # Retrieve the final log-likelihood ratios.
        llr = np.array(
            decoder.log_prob_ratios,
            dtype=np.float64,
        )

        # Convert LLRs into posterior error probabilities.
        p_error = expit(-llr)

        # Compute the residual syndrome.
        predicted_syndrome = (self.H @ correction) % 2
        residual = syndrome ^ predicted_syndrome

        converged = not np.any(residual)

        # Retrieve the reported BP iteration count.
        iterations = int(
            getattr(
                decoder,
                "iterations",
                getattr(decoder, "iter", -1),
            )
        )

        # Correct the iteration reporting issue in the original
        # modified LDPC implementation under the MAX rule.
        if stopping_rule == "max" and not converged:
            iterations = max_iter

        # Retrieve the LLR history from the modified library.
        history = np.asarray(
            decoder.acf_history,
            dtype=np.float64,
        )

        probability_history = None

        if history.size > 0:
            history = np.atleast_2d(history)

            if history.shape[1] != self.num_errors:
                raise ValueError("Incorrect BP history dimensions.")

            probability_history = expit(-history)

        return BPResult(
            correction=correction,
            llr=llr,
            p_error=p_error,
            converged=converged,
            residual=residual,
            iterations=iterations,
            probability_history=probability_history,
        )
