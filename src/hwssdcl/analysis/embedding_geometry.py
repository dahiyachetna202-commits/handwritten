"""UMAP, silhouette and k-NN label agreement helpers (Fig. 6)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import silhouette_score

__all__ = ["silhouette_from_labels", "knn_label_agreement", "umap_project"]


def silhouette_from_labels(X: np.ndarray, y: np.ndarray) -> float:
    if np.unique(y).size < 2:
        return float("nan")
    return float(silhouette_score(X, y, metric="euclidean"))


def knn_label_agreement(X: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    """Mean fraction of a node's k nearest neighbours that share its label."""
    from sklearn.neighbors import NearestNeighbors
    y = np.asarray(y, dtype=np.int64)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X)
    _, idx = nn.kneighbors(X)
    idx = idx[:, 1:]              # exclude self
    agree = (y[idx] == y[:, None]).mean(axis=1)
    return float(agree.mean())


def umap_project(X: np.ndarray, n_neighbors: int = 15,
                 min_dist: float = 0.1, seed: int = 0) -> np.ndarray:
    """2-D UMAP projection (McInnes, Healy & Melville, 2018)."""
    from umap import UMAP
    u = UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)
    return u.fit_transform(X)
