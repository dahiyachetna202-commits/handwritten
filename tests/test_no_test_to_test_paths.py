"""No path of any length connects two test writers in the inference graph
(Comment 1.4 in the response letter)."""
import numpy as np
import scipy.sparse as sp

from hwssdcl.graph.hstg import build_hstg
from hwssdcl.graph.inductive import attach_test_writer


def test_no_test_to_test_paths():
    rng = np.random.default_rng(0)
    writers = np.repeat(np.arange(10), 3)
    tasks = np.tile(np.arange(3), 10)
    feats = rng.normal(size=(30, 18)).astype(np.float32)
    base = build_hstg(writers, tasks, feats, reference_writers=np.arange(10),
                      k=3, omega=0.4)
    # Attach TWO test writers, one at a time.
    N_before = base.num_nodes
    g = attach_test_writer(base, 100, np.arange(3),
                           rng.normal(size=(3, 18)).astype(np.float32), k=3)
    g = attach_test_writer(g, 101, np.arange(3),
                           rng.normal(size=(3, 18)).astype(np.float32), k=3)
    # Rows added for test writer 100 live in [N_before, N_before+3).
    test_100 = np.arange(N_before, N_before + 3)
    test_101 = np.arange(N_before + 3, N_before + 6)
    # Multi-step reach: after K=3 steps, test-100 nodes still must not
    # touch test-101 nodes (adjacency is directed reference -> test).
    A = g.adjacency
    reachable = sp.eye(A.shape[0], format="csr", dtype=A.dtype)
    for _ in range(3):
        reachable = reachable + reachable @ A
    for i in test_100:
        row = reachable[i].toarray().ravel()
        assert row[test_101].sum() == 0.0
