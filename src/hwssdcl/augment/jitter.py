"""Gaussian jitter of characteristics.

Amplitude scaling and time warping are deliberately NOT applied: bradykinesia
and micrographia present exactly as reduced speed and reduced size, so a
transform that rescales either alters the label it should preserve. The
amplitude-scaling ablation A7 tests that choice rather than assuming it.
"""
from __future__ import annotations

import numpy as np

__all__ = ["add_gaussian_jitter"]


def add_gaussian_jitter(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0.0:
        return x
    return x + rng.normal(loc=0.0, scale=sigma, size=x.shape).astype(x.dtype)
