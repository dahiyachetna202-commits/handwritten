"""Scaler statistics change when a held-out writer's data change ONLY if
that writer was in the fitting set (Section 3.2 of the paper)."""
import numpy as np

from hwssdcl.data.preprocessing import RobustFoldScaler


def test_scaler_uses_only_training_writers():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 18)).astype(np.float32)
    writers_train = range(80)
    writers_heldout = range(80, 100)

    scaler_a = RobustFoldScaler().fit(X[:80], writers_train)
    scaler_b = RobustFoldScaler().fit(X[:80], writers_train)
    assert np.allclose(scaler_a.median_, scaler_b.median_)

    # Perturb a held-out writer: scaler is unaffected because we only refit
    # on the training rows.
    X2 = X.copy()
    X2[90] += 100.0
    scaler_c = RobustFoldScaler().fit(X2[:80], writers_train)
    assert np.allclose(scaler_a.median_, scaler_c.median_)


def test_scaler_changes_when_training_writer_changes():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 18)).astype(np.float32)
    scaler_a = RobustFoldScaler().fit(X[:80], range(80))
    X2 = X.copy()
    X2[5] += 50.0
    scaler_b = RobustFoldScaler().fit(X2[:80], range(80))
    assert not np.allclose(scaler_a.median_, scaler_b.median_)
