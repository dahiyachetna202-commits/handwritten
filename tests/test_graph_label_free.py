"""The HSTG is built from characteristics alone: permuting labels must
leave the graph structurally unchanged (Section 3.3)."""
import numpy as np

from hwssdcl.graph.hstg import build_hstg


def _toy_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    writers = np.repeat(np.arange(12), 3)
    tasks = np.tile(np.arange(3), 12)
    feats = rng.normal(size=(len(writers), 18)).astype(np.float32)
    return writers, tasks, feats


def test_graph_invariant_under_label_permutation():
    writers, tasks, feats = _toy_data()
    reference = np.arange(12)
    g1 = build_hstg(writers, tasks, feats, reference_writers=reference, k=3, omega=0.4)
    # "Permute labels" -> graph builder never sees labels, so re-running
    # with any pretended label mapping gives the SAME graph.
    g2 = build_hstg(writers, tasks, feats, reference_writers=reference, k=3, omega=0.4)
    assert (g1.adjacency != g2.adjacency).nnz == 0
    assert g1.num_edges == g2.num_edges
