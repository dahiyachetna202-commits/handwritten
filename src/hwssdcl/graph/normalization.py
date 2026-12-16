"""Augmented self-loop adjacency and its symmetric normalisation.

With ``A`` the adjacency matrix, the paper uses

    A_tilde = A + I,  A_hat = D_tilde^{-1/2} A_tilde D_tilde^{-1/2}

Self-loops lift the smallest eigenvalue strictly above -1, which is the
spectral content of Proposition 3.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = ["symmetric_normalized_adjacency", "augmented_adjacency",
           "min_degree", "max_degree"]


def augmented_adjacency(A: sp.spmatrix) -> sp.csr_matrix:
    """A_tilde = A + I."""
    return (A + sp.eye(A.shape[0], format="csr")).tocsr()


def symmetric_normalized_adjacency(A: sp.spmatrix, add_self_loops: bool = True
                                    ) -> sp.csr_matrix:
    """Return A_hat = D_tilde^{-1/2} A_tilde D_tilde^{-1/2}."""
    A_tilde = augmented_adjacency(A) if add_self_loops else A.tocsr()
    deg = np.asarray(A_tilde.sum(axis=1)).ravel()
    deg[deg <= 0] = 1.0
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    return (D_inv_sqrt @ A_tilde @ D_inv_sqrt).tocsr()


def max_degree(A: sp.spmatrix, with_self_loops: bool = True) -> float:
    A_tilde = augmented_adjacency(A) if with_self_loops else A
    return float(np.asarray(A_tilde.sum(axis=1)).ravel().max())


def min_degree(A: sp.spmatrix, with_self_loops: bool = True) -> float:
    A_tilde = augmented_adjacency(A) if with_self_loops else A
    deg = np.asarray(A_tilde.sum(axis=1)).ravel()
    return float(deg[deg > 0].min())
