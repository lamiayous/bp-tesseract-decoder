from dataclasses import dataclass

import numpy as np


@dataclass
class DecoderResult:
    """Result returned by a decoding algorithm."""

    correction: set[int]
    success: bool

    cost: float | None = None

    nodes_expanded: int = 0
    nodes_generated: int = 0

    bp_converged: bool | None = None
    used_astar: bool = False

    bp_time: float = 0.0
    astar_time: float = 0.0

    gate_mask: np.ndarray | None = None
