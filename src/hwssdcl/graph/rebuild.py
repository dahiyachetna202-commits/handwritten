"""Graph rebuild helpers used by the graph-aware perturbation analysis
(Section 8 of the paper, Eqs. 14 and 15).
"""
from __future__ import annotations

import numpy as np

from .hstg import HSTG, build_hstg

__all__ = ["rebuild_with_perturbed_writer"]


def rebuild_with_perturbed_writer(
    base: HSTG,
    reference_writers: np.ndarray,
    perturbed_writer_id: int,
    perturbed_features: np.ndarray,
    writer_task_rows: dict[int, np.ndarray],
    k: int,
    omega: float,
) -> HSTG:
    """Replace one writer's features in the HSTG and rebuild its edges.

    Used to measure how much of a feature perturbation's effect is carried
    by topology (``Delta^G``) vs. by features with the graph held fixed
    (``Delta^fix``).
    """
    features = base.features.copy()
    rows = writer_task_rows[int(perturbed_writer_id)]
    assert perturbed_features.shape == (len(rows), features.shape[1])
    features[rows] = perturbed_features.astype(np.float32)

    writer_ids = base.nodes[:, 0]
    task_indices = base.nodes[:, 1]
    return build_hstg(
        writer_ids=writer_ids,
        task_indices=task_indices,
        features=features,
        reference_writers=reference_writers,
        k=k,
        omega=omega,
    )
