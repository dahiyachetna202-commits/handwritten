"""Task-node drop: drop whole nodes together with their edges.

Simulates an incomplete protocol. The node set surviving in BOTH views is
the set ``S`` over which the attraction term is computed (Eq. 3).
"""
from __future__ import annotations

import numpy as np

__all__ = ["drop_tasks"]


def drop_tasks(n_nodes: int, p_task: float, rng: np.random.Generator) -> np.ndarray:
    """Return a boolean mask of nodes KEPT in a view."""
    keep = rng.random(n_nodes) >= p_task
    # Keep at least one node to avoid degenerate views
    if not keep.any():
        keep[rng.integers(0, n_nodes)] = True
    return keep
