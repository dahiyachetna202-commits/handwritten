"""Edge dropping on a sparse adjacency."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = ["drop_edges"]


def drop_edges(A: sp.csr_matrix, p_edge: float, rng: np.random.Generator) -> sp.csr_matrix:
    """Return a copy of ``A`` with each UPPER-TRIANGLE edge dropped at rate p_edge
    (dropping a mirror pair together to keep the matrix symmetric)."""
    A_up = sp.triu(A, k=1).tocoo()
    keep_mask = rng.random(A_up.nnz) >= p_edge
    A_kept = sp.coo_matrix(
        (A_up.data[keep_mask], (A_up.row[keep_mask], A_up.col[keep_mask])),
        shape=A.shape,
    ).tocsr()
    # Add the diagonal (self-loops) back as they were
    diag = sp.diags(A.diagonal(), format="csr")
    return (A_kept + A_kept.T + diag).tocsr()
