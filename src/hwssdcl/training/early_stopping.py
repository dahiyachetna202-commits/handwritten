"""Early stopping + checkpointing by inner-validation metric or loss plateau."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

__all__ = ["EarlyStopping"]


@dataclass
class EarlyStopping:
    patience: int = 20
    mode: str = "max"           # "max" for balanced accuracy, "min" for loss
    min_delta: float = 1e-4
    best_score: float | None = field(default=None, init=False)
    best_epoch: int = field(default=-1, init=False)
    best_state: dict | None = field(default=None, init=False)
    counter: int = field(default=0, init=False)
    stopped: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")

    def update(self, score: float, epoch: int, model: torch.nn.Module) -> bool:
        improved = (
            self.best_score is None
            or (self.mode == "max" and score > self.best_score + self.min_delta)
            or (self.mode == "min" and score < self.best_score - self.min_delta)
        )
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped = True
        return self.stopped

    def restore(self, model: torch.nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
