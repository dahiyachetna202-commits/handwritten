"""Mechanism quantities tested in Section 7.3 of the paper.

Each function corresponds to a Proposition:

* :func:`repulsion_gradient_share` - Proposition 2 (should be exactly zero
  for HW-SSDCL; strictly positive when the same loss is read from
  propagated embeddings).
* :func:`effective_rank`, :func:`ppr_condition_number` - Proposition 3.
* :func:`self_coefficient`, :func:`self_norm_ratio` - Proposition 5 and
  Eq. (12) of the paper.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = [
    "repulsion_gradient_share",
    "effective_rank",
    "ppr_condition_number",
    "self_coefficient",
    "self_norm_ratio",
]


def repulsion_gradient_share(grad_through_aggregation: np.ndarray,
                              grad_total: np.ndarray) -> float:
    """Share of a repulsion gradient's L2 norm that reaches neighbours
    through aggregation."""
    num = float(np.linalg.norm(grad_through_aggregation))
    den = float(np.linalg.norm(grad_total))
    if den < 1e-12:
        return 0.0
    return num / den


def effective_rank(H: np.ndarray) -> float:
    """O. Roy and M. Vetterli, 2007."""
    H = np.asarray(H, dtype=np.float64)
    _, s, _ = np.linalg.svd(H, full_matrices=False)
    s = s[s > 1e-12]
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def ppr_condition_number(A_hat: sp.spmatrix, alpha: float, K: int = 20) -> float:
    """Condition number of the truncated PPR operator Pi_K."""
    N = A_hat.shape[0]
    try:
        mu_min = float(spla.eigsh(A_hat.astype(np.float64), k=1, which="SA",
                                   return_eigenvectors=False)[0])
    except Exception:
        # Fall back to a dense eigendecomposition for very small graphs.
        mu_min = float(np.linalg.eigvalsh(A_hat.toarray().astype(np.float64))[0])
    denom_low  = 1 - (1 - alpha) * mu_min
    denom_high = alpha
    return denom_low / denom_high


def self_coefficient(A_hat: sp.spmatrix, alpha: float, K: int) -> np.ndarray:
    """Diagonal of Pi_K: self-coefficient for every node (Proposition 5(i))."""
    N = A_hat.shape[0]
    I = sp.eye(N, format="csr", dtype=np.float32)
    coef = alpha * I.toarray()
    Ak = I.toarray()
    for _ in range(K - 1):
        Ak = A_hat @ Ak
        coef += alpha * (1 - alpha) ** (_ + 1) * Ak
    # add the final truncated term
    Ak = A_hat @ Ak
    coef += (1 - alpha) ** K * Ak
    return np.asarray(coef.diagonal()).ravel()


def self_norm_ratio(Pi_diag: np.ndarray, d_tilde: np.ndarray) -> np.ndarray:
    """Lower bound on ||[Pi_K]_nn u_n|| / ||h_n|| from Eq. (12)."""
    d_min = float(d_tilde.min())
    ratio = Pi_diag * np.sqrt(d_min / np.maximum(d_tilde, 1e-9))
    return ratio.astype(np.float64)
