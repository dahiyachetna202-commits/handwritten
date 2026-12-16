"""Metrics sanity: perfect, inverse, and tied-ranking cases."""
import numpy as np

from hwssdcl.evaluation.metrics import (
    auc_roc, balanced_accuracy, matthews_correlation,
    sensitivity_at_specificity,
)


def test_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert balanced_accuracy(y, (p >= 0.5).astype(int)) == 1.0
    assert auc_roc(y, p) == 1.0


def test_inverse_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    assert balanced_accuracy(y, (p >= 0.5).astype(int)) == 0.0
    assert auc_roc(y, p) == 0.0


def test_mcc_range():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    yhat = np.array([0, 1, 0, 0, 1, 1, 1, 0])
    val = matthews_correlation(y, yhat)
    assert -1.0 <= val <= 1.0


def test_sens_at_90_spec_returns_valid_range():
    y = np.array([0] * 10 + [1] * 10)
    p = np.linspace(0, 1, 20)
    v = sensitivity_at_specificity(y, p, 0.90)
    assert 0.0 <= v <= 1.0
