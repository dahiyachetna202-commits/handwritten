"""Inductive attachment of a test writer to a reference HSTG.

Each test writer attaches to its OWN augmented copy of the reference
graph. Edges are directed reference -> test: the reference embeddings are
computed once and never receive a message from a test node, so per-writer
predictions are invariant to the order and batch in which test writers
are scored (Section 6.1, Comment 1.4 in the response letter).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .hstg import HSTG, _cosine_topk

__all__ = ["attach_test_writer"]


def attach_test_writer(
    base: HSTG,
    test_writer_id: int,
    test_task_indices: np.ndarray,
    test_features: np.ndarray,
    k: int = 10,
    omega: float = 0.5,
) -> HSTG:
    """Return a new HSTG containing the reference graph plus one test writer.

    Only reference -> test edges are inserted, and the test rows of the
    propagation matrix must be normalised by the test node's own degree
    (handled by :func:`symmetric_normalized_adjacency` downstream).
    """
    Nref = base.num_nodes
    Ntest = test_features.shape[0]
    N = Nref + Ntest

    # Combined node list and features
    new_nodes = np.concatenate([
        base.nodes,
        np.stack([np.full(Ntest, test_writer_id, dtype=np.int64),
                  test_task_indices.astype(np.int64)], axis=1),
    ], axis=0)
    new_features = np.concatenate([base.features, test_features.astype(np.float32)], axis=0)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    # Intra-test-writer edges between the test writer's own task nodes
    for a in range(Ntest):
        for b in range(a + 1, Ntest):
            # Both directions: these are intra-writer links, undirected
            rows.append(Nref + a); cols.append(Nref + b); data.append(omega)
            rows.append(Nref + b); cols.append(Nref + a); data.append(omega)

    # Inter-writer edges: reference -> test, same task, top-k cosine
    base_tasks = base.nodes[:, 1]
    for a in range(Ntest):
        t = int(test_task_indices[a])
        same_task_ref = np.where(base_tasks == t)[0]
        if same_task_ref.size == 0:
            continue
        combined_features = new_features
        # self row is Nref + a, pick k nearest from reference rows
        nbrs = _cosine_topk(combined_features, k, same_task_ref, self_row=Nref + a)
        for j in nbrs:
            # Directed reference -> test ONLY
            rows.append(int(j)); cols.append(Nref + a); data.append(1.0)

    extra = sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()
    # Build block-structured adjacency: reference block unchanged, test block from `extra`.
    A = sp.lil_matrix((N, N), dtype=np.float32)
    A[:Nref, :Nref] = base.adjacency
    A = A.tocsr() + extra
    new_wi = {w: list(ids) for w, ids in base.writer_index.items()}
    new_wi.setdefault(int(test_writer_id), []).extend(range(Nref, N))
    return HSTG(nodes=new_nodes, features=new_features, adjacency=A,
                writer_index=new_wi)
