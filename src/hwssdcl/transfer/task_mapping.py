"""Mapping of target-cohort tasks to source-cohort task embeddings.

A target exam type with a source equivalent inherits that task embedding
(spiral to spiral). One without receives the mean of the source task
embeddings. The ``ablate_unseen_task_rule`` entry points test the
alternatives in Section 7.5.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch

__all__ = ["map_task_embeddings", "ablate_unseen_task_rule"]


def map_task_embeddings(
    source_embeddings: torch.Tensor,     # (n_source_tasks, D)
    source_task_names: list[str],
    target_task_names: list[str],
    equivalence: Mapping[str, str],      # target_task -> source_task
    unseen_rule: str = "mean",           # 'mean' | 'zero' | 'nearest'
    source_features: torch.Tensor | None = None,
    target_features: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the target task-embedding table from the source embeddings."""
    src_index = {name: i for i, name in enumerate(source_task_names)}
    D = source_embeddings.shape[-1]
    out = torch.zeros(len(target_task_names), D, dtype=source_embeddings.dtype)
    for t_idx, t_name in enumerate(target_task_names):
        if t_name in equivalence and equivalence[t_name] in src_index:
            out[t_idx] = source_embeddings[src_index[equivalence[t_name]]]
        else:
            if unseen_rule == "mean":
                out[t_idx] = source_embeddings.mean(dim=0)
            elif unseen_rule == "zero":
                out[t_idx] = torch.zeros(D, dtype=source_embeddings.dtype)
            elif unseen_rule == "nearest":
                if source_features is None or target_features is None:
                    raise ValueError("'nearest' requires source/target features")
                dists = torch.cdist(target_features[t_idx].unsqueeze(0), source_features)
                out[t_idx] = source_embeddings[dists.argmin()]
            else:
                raise ValueError(f"Unknown unseen_rule {unseen_rule!r}")
    return out


def ablate_unseen_task_rule(rule: str) -> str:
    """Return the next unseen-task rule for the Table 5 ablation."""
    choices = ("mean", "zero", "nearest", "drop")
    if rule not in choices:
        raise ValueError(f"rule must be one of {choices}")
    return rule
