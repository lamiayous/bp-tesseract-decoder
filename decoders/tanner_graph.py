
import numpy as np


class TannerGraph:
    """Tanner graph constructed from a binary parity-check matrix H."""

    def __init__(self, H: np.ndarray):
        H = np.asarray(H)
        if H.ndim != 2:
            raise ValueError("H must be a two-dimensional matrix.")

        if not np.all((H == 0) | (H == 1)):
            raise ValueError("H must be a binary matrix.")

        self.H = H.astype(np.uint8)
        self.num_detectors, self.num_errors = self.H.shape

        self.error_to_detectors = {
            e: set() for e in range(1, self.num_errors + 1)
        }

        self.detector_to_errors = {
            d: set() for d in range(1, self.num_detectors + 1)
        }

        self._build_mappings()

    def _build_mappings(self):
        """Construct detector-to-error and error-to-detector mappings."""
        rows, cols = np.nonzero(self.H)

        for d, e in zip(rows, cols):
            self.error_to_detectors[e + 1].add(d + 1)
            self.detector_to_errors[d + 1].add(e + 1)

    def activated_detectors(self, errors: set[int]) -> set[int]:
        """Return the detectors activated by a set of errors."""
        activated = set()

        for e in errors:
            activated ^= self.error_to_detectors[e]

        return activated

    def syndrome_from_errors(self, errors: set[int]) -> np.ndarray:
        """Compute the binary syndrome corresponding to an error set."""
        return set_to_bits(
            self.activated_detectors(errors),
            self.num_detectors,
        )


def bits_to_set(bits) -> set[int]:
    """Convert a binary vector into a set of one-based indices."""
    return {i + 1 for i, bit in enumerate(bits) if bit == 1}


def set_to_bits(indices, size: int) -> np.ndarray:
    """Convert a set of one-based indices into a binary vector."""
    bits = np.zeros(size, dtype=np.uint8)

    for i in indices:
        if not 1 <= i <= size:
            raise ValueError(f"Index {i} is outside the valid range.")

        bits[i - 1] = 1

    return bits
