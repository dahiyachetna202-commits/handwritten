"""Mechanism checks, explanations and embedding geometry (Sections 5, 7.3, 8).

Submodules that need PyTorch (``integrated_gradients``) or UMAP
(``embedding_geometry``) are imported lazily so the core mechanism checks
can run without those dependencies installed.
"""
from .direction_retention import direction_retention
from .graph_aware_perturbation import graph_aware_perturbation
from .mechanism import (
    effective_rank,
    ppr_condition_number,
    repulsion_gradient_share,
    self_coefficient,
    self_norm_ratio,
)

__all__ = [
    "repulsion_gradient_share", "effective_rank", "ppr_condition_number",
    "self_coefficient", "self_norm_ratio",
    "direction_retention", "graph_aware_perturbation",
]
