"""Integrated gradients of a writer's logit with respect to that writer's
own characteristics, every other writer held fixed, with the training
median as baseline (Section 4.4, Sundararajan et al., 2017).

Attributions are summed per family and per task so the three-level
explanation of Section 4.4 can be written: characteristic family, task,
reference writers.
"""
from __future__ import annotations

import numpy as np
import torch

from ..data.families import FAMILIES, FAMILY_INDEX

__all__ = ["integrated_gradient_per_family"]


def integrated_gradient_per_family(
    model,                                        # HWSSDCLDetector or baseline
    baseline: np.ndarray,                         # (T_i, 18)  training median
    actual: np.ndarray,                           # (T_i, 18)  writer's actual values
    task_idx: np.ndarray,                         # (T_i,)
    A_hat: torch.Tensor,
    writer_node_indices: np.ndarray,              # rows in A_hat for this writer
    n_steps: int = 50,
) -> dict[str, float]:
    """Return a dict mapping family name -> summed |attribution|."""
    base = torch.as_tensor(baseline, dtype=torch.float32)
    act  = torch.as_tensor(actual,   dtype=torch.float32)
    t    = torch.as_tensor(task_idx, dtype=torch.long)
    ig   = torch.zeros_like(base)
    for s in range(1, n_steps + 1):
        alpha = s / n_steps
        xs = (base + alpha * (act - base)).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        u = model.encode(xs, t)
        # Only this writer's nodes are propagated so the gradient stays
        # tied to the writer's own characteristics.
        h = model.propagate(u, A_hat)[writer_node_indices]
        logit, _ = model.pool_and_classify(h)
        logit.backward()
        ig += xs.grad.detach()
    ig = (act - base) * ig / n_steps
    out: dict[str, float] = {}
    for fam in FAMILIES:
        sl = FAMILY_INDEX[fam]
        out[fam] = float(ig[..., sl].abs().sum().item())
    total = sum(out.values()) or 1.0
    return {fam: v / total for fam, v in out.items()}
