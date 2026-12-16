"""FT-Transformer [Gorishniy et al., NeurIPS 2021]."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .._base import BaseDetector

__all__ = ["FTTransformerDetector"]


class FTTransformerDetector(BaseDetector):
    def __init__(self, d_token: int = 96, n_blocks: int = 3,
                 attention_dropout: float = 0.1, ffn_dropout: float = 0.1,
                 epochs: int = 200, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-5, **kwargs) -> None:
        super().__init__(d_token=d_token, n_blocks=n_blocks,
                         attention_dropout=attention_dropout, ffn_dropout=ffn_dropout,
                         epochs=epochs, learning_rate=learning_rate,
                         weight_decay=weight_decay, **kwargs)
        from rtdl import FTTransformer
        self.d_token = d_token
        self.n_blocks = n_blocks
        self.attn_dp = attention_dropout
        self.ffn_dp  = ffn_dropout
        self.epochs = epochs
        self.lr = learning_rate
        self.wd = weight_decay
        self.model: FTTransformer | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FTTransformerDetector":
        from rtdl import FTTransformer
        torch.manual_seed(0)
        self.model = FTTransformer.make_default(
            n_num_features=X.shape[1], cat_cardinalities=[], d_out=1,
        )
        xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.float32)
        optim = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        pos_weight = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)])
        for _ in range(self.epochs):
            self.model.train(); optim.zero_grad()
            logits = self.model(xt, None).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_weight)
            loss.backward(); optim.step()
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.as_tensor(X, dtype=torch.float32), None).squeeze(-1)
            return torch.sigmoid(logits).numpy()
