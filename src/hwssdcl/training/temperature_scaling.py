"""Temperature scaling on the inner-validation predictions (Guo et al., 2017)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TemperatureScaler"]


class TemperatureScaler:
    """Fit a single scalar ``T`` so that log probs minimise the cross-entropy."""

    def __init__(self, max_iter: int = 200, lr: float = 1e-2) -> None:
        self.T: float = 1.0
        self.max_iter = max_iter
        self.lr = lr

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        logits_t = torch.as_tensor(logits, dtype=torch.float32)
        y_t = torch.as_tensor(y_true, dtype=torch.float32)
        log_T = nn.Parameter(torch.zeros(1))  # T = exp(log_T), kept positive
        optim = torch.optim.LBFGS([log_T], lr=self.lr, max_iter=self.max_iter)

        def closure() -> torch.Tensor:
            optim.zero_grad()
            T = torch.exp(log_T)
            loss = F.binary_cross_entropy_with_logits(logits_t / T, y_t)
            loss.backward()
            return loss

        optim.step(closure)
        self.T = float(torch.exp(log_T.detach()).item())
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-logits / self.T))
