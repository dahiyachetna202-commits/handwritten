"""Proposition 5 and Eq. (12): diag(Pi_K) >= alpha and the norm-ratio bound."""
import numpy as np
import scipy.sparse as sp

from hwssdcl.analysis.mechanism import self_coefficient, self_norm_ratio
from hwssdcl.graph.normalization import (
    augmented_adjacency, symmetric_normalized_adjacency,
)


def _random_graph(n=30, p=0.2, seed=0):
    rng = np.random.default_rng(seed)
    mask = rng.random((n, n)) < p
    mask = np.triu(mask, k=1)
    mask |= mask.T
    return sp.csr_matrix(mask.astype(np.float32))


def test_diagonal_above_alpha():
    for seed in range(5):
        A = _random_graph(seed=seed)
        A_hat = symmetric_normalized_adjacency(A)
        for alpha in (0.10, 0.15, 0.20):
            diag = self_coefficient(A_hat, alpha=alpha, K=20)
            assert (diag >= alpha - 1e-6).all()


def test_norm_ratio_bound_holds():
    A = _random_graph(seed=42)
    A_hat = symmetric_normalized_adjacency(A)
    d_tilde = np.asarray(augmented_adjacency(A).sum(axis=1)).ravel()
    for alpha in (0.10, 0.15, 0.20):
        diag = self_coefficient(A_hat, alpha=alpha, K=20)
        bound = alpha * np.sqrt(d_tilde.min() / np.maximum(d_tilde, 1e-9))
        ratio = self_norm_ratio(diag, d_tilde)
        assert np.all(ratio >= bound - 1e-6)
