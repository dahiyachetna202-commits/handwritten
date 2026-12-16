"""Hierarchical seed schedule.

The schedule is stated once in ``configs/protocol/seeds.yaml`` and consumed
here so every script derives seeds from the same rule. See Section 6.2 of
the paper.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np

__all__ = ["SeedSchedule", "apply"]


@dataclass(frozen=True)
class SeedSchedule:
    """Hierarchical seeds for repeat r, outer fold f, configuration c."""

    repeat: int
    outer_fold: int = 0
    config: int = 0

    @property
    def outer_split(self) -> int:
        return self.repeat

    @property
    def inner_split(self) -> int:
        return 1000 * self.repeat + self.outer_fold

    @property
    def model_init(self) -> int:
        return 10000 * self.repeat + 100 * self.outer_fold + self.config

    @property
    def config_sampling(self) -> int:
        return 500000 + self.repeat

    @property
    def numpy_random_state(self) -> int:
        return self.repeat * 101 + self.outer_fold


def apply(sched: SeedSchedule, deterministic: bool = True) -> None:
    """Fix every RNG we touch to the given schedule's model-init seed."""
    seed = sched.model_init
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except ImportError:
        pass
