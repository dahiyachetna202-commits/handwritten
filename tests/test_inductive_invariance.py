"""One-at-a-time and batch scoring must agree up to tolerance (Comment 1.4)."""
import numpy as np
import torch

from hwssdcl.graph.hstg import build_hstg
from hwssdcl.graph.inductive import attach_test_writer
from hwssdcl.graph.normalization import symmetric_normalized_adjacency
from hwssdcl.models.hw_ssdcl import HWSSDCLDetector


def _features(rng, n):
    return rng.normal(size=(n, 18)).astype(np.float32)


def test_order_invariance_of_inductive_scoring():
    rng = np.random.default_rng(0)
    writers = np.repeat(np.arange(8), 3)
    tasks = np.tile(np.arange(3), 8)
    feats = _features(rng, 24)
    ref = build_hstg(writers, tasks, feats, reference_writers=np.arange(8), k=3, omega=0.4)

    # Attach two test writers A, B in two orders. Their individual
    # per-writer scores should match either way.
    model = HWSSDCLDetector(n_task_types=3)
    model.eval()

    def score(writer_graph, node_rows):
        A_hat = torch.as_tensor(
            symmetric_normalized_adjacency(writer_graph.adjacency).toarray(),
            dtype=torch.float32,
        )
        X = torch.as_tensor(writer_graph.features, dtype=torch.float32)
        t = torch.as_tensor(writer_graph.nodes[:, 1], dtype=torch.long)
        with torch.no_grad():
            u = model.encode(X, t)
            h = model.propagate(u, A_hat)
        H_w = h[node_rows]
        logit, _ = model.pool_and_classify(H_w)
        return float(torch.sigmoid(logit).item())

    N0 = ref.num_nodes
    # Writer A alone
    gA = attach_test_writer(ref, 100, np.arange(3), _features(rng, 3), k=3)
    pA_alone = score(gA, np.arange(N0, N0 + 3))

    # Writer B alone
    gB = attach_test_writer(ref, 101, np.arange(3), _features(rng, 3), k=3)
    pB_alone = score(gB, np.arange(N0, N0 + 3))

    # A then B, both attached but scored per writer (directed ref->test
    # means A does not influence B even when both are present).
    gAB = attach_test_writer(ref, 100, np.arange(3), gA.features[N0:], k=3)
    gAB = attach_test_writer(gAB, 101, np.arange(3), gB.features[N0:], k=3)
    pA_together = score(gAB, np.arange(N0, N0 + 3))
    pB_together = score(gAB, np.arange(N0 + 3, N0 + 6))

    assert abs(pA_alone - pA_together) < 1e-4
    assert abs(pB_alone - pB_together) < 1e-4
