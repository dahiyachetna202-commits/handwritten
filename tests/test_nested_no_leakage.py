"""No inner-validation or outer-test writer enters Stage 1, the scaler or
the graph during selection (Comments 1.3 and 2.3)."""
import numpy as np

from hwssdcl.evaluation.nested_cv import make_inner_folds, make_outer_folds


def test_outer_test_writers_absent_from_inner_folds():
    rng = np.random.default_rng(0)
    writers = np.arange(100)
    labels = (rng.random(100) < 0.5).astype(np.int64)
    outer = make_outer_folds(writers, labels, repeat=0, n_folds=5)
    for tr, te in outer:
        assert set(tr).isdisjoint(set(te))
        inner = make_inner_folds(tr, labels[np.isin(writers, tr)],
                                 repeat=0, outer_fold=0, n_folds=5)
        for in_w, va_w in inner:
            assert set(in_w).isdisjoint(set(te))
            assert set(va_w).isdisjoint(set(te))
            assert set(in_w).isdisjoint(set(va_w))


def test_fold_assignment_is_deterministic():
    writers = np.arange(80)
    labels = np.array([0, 1] * 40)
    a = make_outer_folds(writers, labels, repeat=3, n_folds=5)
    b = make_outer_folds(writers, labels, repeat=3, n_folds=5)
    for (atr, ate), (btr, bte) in zip(a, b):
        assert np.array_equal(atr, btr)
        assert np.array_equal(ate, bte)
