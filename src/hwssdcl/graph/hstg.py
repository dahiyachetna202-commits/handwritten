"""Build the Handwriting Subject-Task Graph (HSTG), Section 3.3 of the paper.

Nodes are (writer, task) pairs. Intra-writer edges join every pair of a
writer's tasks at weight ``omega``; inter-writer edges join a node at weight
one to the ``k`` most similar performances of the **same task** among the
reference writers (Eq. 1). Diagnoses are never consulted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

__all__ = ["HSTG", "build_hstg"]


@dataclass
class HSTG:
    """Materialised Handwriting Subject-Task Graph."""

    nodes: np.ndarray           # (N, 2) int: (writer_id, task_idx)
    features: np.ndarray        # (N, D) float32
    adjacency: sp.csr_matrix    # (N, N) weighted adjacency (not yet normalised)
    writer_index: dict          # writer_id -> row indices in `nodes`

    def __len__(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def num_nodes(self) -> int:
        return len(self)

    @property
    def num_edges(self) -> int:
        """Undirected edge count (without counting reversed duplicates)."""
        return int(sp.triu(self.adjacency, k=1).nnz)


def _cosine_topk(X: np.ndarray, k: int, same_task_rows: np.ndarray,
                 self_row: int) -> np.ndarray:
    """Return the k indices (within same_task_rows) most cosine-similar to X[self_row].
    Self is excluded."""
    v = X[self_row]
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-12 or same_task_rows.size == 0:
        return np.empty(0, dtype=np.int64)
    Y = X[same_task_rows]
    Y_norm = np.linalg.norm(Y, axis=1)
    denom = np.maximum(v_norm * Y_norm, 1e-12)
    sims = (Y @ v) / denom
    # exclude self by setting its similarity to -inf
    same_task_rows = np.asarray(same_task_rows)
    mask = same_task_rows != self_row
    sims = np.where(mask, sims, -np.inf)
    if k >= sims.size:
        order = np.argsort(-sims)
    else:
        order = np.argpartition(-sims, k)[:k]
        order = order[np.argsort(-sims[order])]
    return same_task_rows[order]


def build_hstg(
    writer_ids: np.ndarray,
    task_indices: np.ndarray,
    features: np.ndarray,
    reference_writers: np.ndarray,
    k: int = 10,
    omega: float = 0.5,
    similarity: str = "cosine",
) -> HSTG:
    """Construct the HSTG. Labels are never consulted.

    Parameters
    ----------
    writer_ids : (N,) int
    task_indices : (N,) int
    features : (N, D) float32
    reference_writers : (M,) int — subset of writer_ids whose nodes receive
        inter-writer edges. Test writers attach inductively via
        :func:`attach_test_writer`.
    """
    if similarity != "cosine":
        raise NotImplementedError("Only cosine similarity is implemented here.")

    N = features.shape[0]
    nodes = np.stack([writer_ids, task_indices], axis=1).astype(np.int64)
    writer_index: dict = {}
    for i, w in enumerate(writer_ids):
        writer_index.setdefault(int(w), []).append(i)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    # Intra-writer edges: all pairs of tasks of the same writer, weight omega
    for w, ids in writer_index.items():
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size < 2:
            continue
        for a in range(ids.size):
            for b in range(a + 1, ids.size):
                rows.append(int(ids[a])); cols.append(int(ids[b])); data.append(omega)
                rows.append(int(ids[b])); cols.append(int(ids[a])); data.append(omega)

    # Inter-writer edges: same-task top-k cosine neighbours among reference writers
    ref_set = set(int(w) for w in reference_writers)
    task_to_ref_rows: dict[int, np.ndarray] = {}
    for t in np.unique(task_indices):
        rows_t = np.where(task_indices == t)[0]
        rows_ref_t = np.asarray([r for r in rows_t if int(writer_ids[r]) in ref_set],
                                dtype=np.int64)
        task_to_ref_rows[int(t)] = rows_ref_t

    for i in range(N):
        t = int(task_indices[i])
        if int(writer_ids[i]) not in ref_set:
            continue  # test writers attach later, inductively
        same_task_rows = task_to_ref_rows[t]
        nbrs = _cosine_topk(features, k, same_task_rows, self_row=i)
        for j in nbrs:
            rows.append(i);      cols.append(int(j)); data.append(1.0)
            rows.append(int(j)); cols.append(i);      data.append(1.0)

    A = sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()
    # Symmetrise by averaging antiparallel entries (they match if both directions
    # were emitted above; this also handles the one-sided case cleanly).
    A = (A + A.T) * 0.5
    return HSTG(nodes=nodes, features=features.astype(np.float32),
                adjacency=A, writer_index=writer_index)
