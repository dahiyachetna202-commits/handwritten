"""Graph-aware perturbation analysis (Section 8 of the paper, Eqs. 14-15).

Removes one characteristic family at a time, in the order given by the
integrated-gradient ranking, both with the graph held fixed and with the
graph rebuilt after every deletion. Fig. 7 reports the deletion curves.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..data.families import FAMILIES, FAMILY_INDEX

__all__ = ["graph_aware_perturbation"]


@dataclass
class DeletionCurve:
    writer_id: int
    probability_by_step: np.ndarray    # (len(order),) over 0..|F| deletions
    order: list[str]                   # family names in the order deleted


def graph_aware_perturbation(
    writer_id: int,
    writer_features: np.ndarray,              # (T_i, 18) that writer's characteristics
    training_median: np.ndarray,              # (18,) per-fold training median (0 after scaling)
    score_fn_fixed_graph: Callable[[np.ndarray], float],
    score_fn_rebuilt_graph: Callable[[np.ndarray], float],
    order: list[str],
) -> dict[str, DeletionCurve]:
    """Return two deletion curves: graph-fixed vs graph-rebuilt.

    ``score_fn_*`` take the WRITER's perturbed characteristics (shape (T_i, 18))
    and return the probability for that writer under the corresponding
    regime.
    """
    T = writer_features.shape[0]
    base = training_median.astype(np.float64)

    fixed_curve: list[float] = [score_fn_fixed_graph(writer_features)]
    rebuilt_curve: list[float] = [score_fn_rebuilt_graph(writer_features)]
    x_fixed = writer_features.copy()
    x_rebuilt = writer_features.copy()
    for fam in order:
        sl = FAMILY_INDEX[fam]
        x_fixed[:, sl]   = base[sl]
        x_rebuilt[:, sl] = base[sl]
        fixed_curve.append(score_fn_fixed_graph(x_fixed))
        rebuilt_curve.append(score_fn_rebuilt_graph(x_rebuilt))
    return {
        "fixed":   DeletionCurve(writer_id, np.asarray(fixed_curve), list(order)),
        "rebuilt": DeletionCurve(writer_id, np.asarray(rebuilt_curve), list(order)),
    }


def topological_share(fixed: DeletionCurve, rebuilt: DeletionCurve) -> float:
    """Share of the total deletion effect carried by topology alone."""
    total = fixed.probability_by_step[0] - rebuilt.probability_by_step[-1]
    feat  = fixed.probability_by_step[0] - fixed.probability_by_step[-1]
    if total <= 1e-9:
        return 0.0
    return float(max(total - feat, 0.0) / total)
