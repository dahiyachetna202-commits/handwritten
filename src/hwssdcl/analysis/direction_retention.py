"""Retention of the disease-discriminative direction (Eq. 13).

In every outer fold a regularised Fisher discriminant ``w`` is fitted on
the writer-pooled ego embeddings of the training writers alone. Its
separation of the outer-test writers is compared before and after
propagation. :math:`\rho_{DR} = J_H(w) / J_U(w)` is close to 1 when the
discriminative direction survives propagation and well below 1 when it is
attenuated.
"""
from __future__ import annotations

import numpy as np

__all__ = ["direction_retention", "fisher_discriminant"]


def fisher_discriminant(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Regularised Fisher linear discriminant ``w``."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    mu0 = X[y == 0].mean(axis=0)
    mu1 = X[y == 1].mean(axis=0)
    Sw = np.cov(X[y == 0].T) * max(int((y == 0).sum() - 1), 1)
    Sw += np.cov(X[y == 1].T) * max(int((y == 1).sum() - 1), 1)
    Sw /= max(X.shape[0] - 2, 1)
    Sw += ridge * np.eye(X.shape[1])
    w = np.linalg.solve(Sw, mu1 - mu0)
    w /= np.linalg.norm(w) + 1e-12
    return w


def _J(w: np.ndarray, X: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> float:
    mu0 = X[y == 0].mean(axis=0); mu1 = X[y == 1].mean(axis=0)
    diff = (w @ (mu1 - mu0)) ** 2
    Sw  = np.cov(X[y == 0].T) * max(int((y == 0).sum() - 1), 1)
    Sw += np.cov(X[y == 1].T) * max(int((y == 1).sum() - 1), 1)
    Sw /= max(X.shape[0] - 2, 1)
    Sw += ridge * np.eye(X.shape[1])
    return float(diff / max(w @ Sw @ w, 1e-12))


def direction_retention(
    U_train: np.ndarray, y_train: np.ndarray,
    U_test: np.ndarray, H_test: np.ndarray, y_test: np.ndarray,
    ridge: float = 1e-3,
) -> float:
    """Return rho_DR = J_H(w) / J_U(w) with w fit on the training ego embeddings."""
    w = fisher_discriminant(U_train, y_train, ridge=ridge)
    J_U = _J(w, U_test, y_test, ridge=ridge)
    J_H = _J(w, H_test, y_test, ridge=ridge)
    return J_H / max(J_U, 1e-12)
