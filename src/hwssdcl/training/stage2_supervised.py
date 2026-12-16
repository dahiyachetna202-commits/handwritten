"""Stage 2: supervised head fitting with class-weighted cross-entropy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from ..models.hw_ssdcl import HWSSDCLDetector
from ..utils.logging import get_logger
from .early_stopping import EarlyStopping

__all__ = ["Stage2Config", "run_stage2"]


@dataclass
class Stage2Config:
    max_epochs: int = 200
    patience: int = 20
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-5
    freeze_encoder: bool = False    # True for the linear probe
    class_weights: tuple[float, float] | None = None


@dataclass
class Stage2Result:
    best_val_bacc: float
    best_epoch: int
    history: list[float]


def _bacc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    pos = max(int((y_true == 1).sum()), 1)
    neg = max(int((y_true == 0).sum()), 1)
    return 0.5 * (tp / pos + tn / neg)


def run_stage2(
    model: HWSSDCLDetector,
    train_loader: Callable[[], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]],
    val_loader: Callable[[], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]],
    cfg: Stage2Config,
) -> Stage2Result:
    """Fit the classification head.

    Each ``loader`` returns a list of per-writer bags, each a tuple
    ``(x, task_idx, A_hat, y)`` with the writer's features already placed
    inside the training graph (train) or that writer's own augmented graph
    (val).
    """
    logger = get_logger("stage2")
    if cfg.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.task_embedding.parameters():
            p.requires_grad = False

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    stopper = EarlyStopping(patience=cfg.patience, mode="max")
    history: list[float] = []

    w_pos = torch.tensor(cfg.class_weights[1] if cfg.class_weights else 1.0,
                         dtype=torch.float32)

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for (x, t, A_hat, y) in train_loader():
            u = model.encode(x, t)
            h = model.propagate(u, A_hat)
            # Writer-level pooling and loss:
            logit, _ = model.pool_and_classify(h)
            target = torch.tensor([float(y)], dtype=torch.float32)
            loss = F.binary_cross_entropy_with_logits(
                logit.unsqueeze(0), target, pos_weight=w_pos,
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
        # Validation
        model.eval()
        preds, ys = [], []
        with torch.no_grad():
            for (x, t, A_hat, y) in val_loader():
                u = model.encode(x, t)
                h = model.propagate(u, A_hat)
                logit, _ = model.pool_and_classify(h)
                preds.append(int(logit.item() > 0.0))
                ys.append(int(y))
        val_bacc = _bacc(np.asarray(ys), np.asarray(preds))
        history.append(val_bacc)
        logger.info("Stage2 epoch %d val_bAcc=%.4f", epoch, val_bacc)
        if stopper.update(val_bacc, epoch, model):
            break
    stopper.restore(model)
    return Stage2Result(best_val_bacc=stopper.best_score or 0.0,
                        best_epoch=stopper.best_epoch,
                        history=history)
