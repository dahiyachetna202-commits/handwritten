"""Family-block masking.

Each of the six characteristic families is masked (set to zero after robust
scaling, equivalently the training median) with probability p_F, as a BLOCK.
Random (per-characteristic) masking is tested only in ablation A6.
"""
from __future__ import annotations

import numpy as np

from ..data.families import FAMILY_INDEX

__all__ = ["mask_family_block", "mask_random"]


def mask_family_block(x: np.ndarray, p_family: float, rng: np.random.Generator) -> np.ndarray:
    """Return a copy of ``x`` with whole families masked independently at rate p_family."""
    x = x.copy()
    for fam, sl in FAMILY_INDEX.items():
        if rng.random() < p_family:
            x[..., sl] = 0.0
    return x


def mask_random(x: np.ndarray, p_characteristic: float, rng: np.random.Generator) -> np.ndarray:
    """Ablation A6: mask one characteristic at a time (not a block)."""
    mask = rng.random(x.shape[-1]) < p_characteristic
    out = x.copy()
    out[..., mask] = 0.0
    return out
