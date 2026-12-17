import numpy as np

from src.metrics import compute_metrics


def test_metrics_values_and_confusion_matrix():
    metrics = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert metrics["balanced_accuracy"] == 0.75
    assert metrics["accuracy"] == 0.75
    np.testing.assert_array_equal(metrics["confusion_matrix"], [[1, 1], [0, 2]])


def test_imbalanced_and_single_class():
    from src.metrics import balanced_accuracy, accuracy, confusion_matrix
    y, pred = [0, 0, 0, 1], [0] * 4
    assert balanced_accuracy(y, pred) == 0.5
    assert accuracy(y, pred) == 0.75
    np.testing.assert_array_equal(confusion_matrix([1, 1], [0, 1]), [[0, 0], [1, 1]])
    assert balanced_accuracy([1, 1], [0, 1]) == 0.5
    assert balanced_accuracy([0], [1]) == 0


def test_invalid_labels():
    import pytest
    for y, pred in [([], []), ([1], [2]), ([0], [0, 1]), ([np.nan], [1])]:
        with pytest.raises(ValueError):
            compute_metrics(y, pred)
