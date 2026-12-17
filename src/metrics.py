"""Binary metrics with rows = truth and columns = prediction."""

import numpy as np
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix


def confusion_matrix(y_true, y_pred):
    for labels in (y_true, y_pred):
        if np.ndim(labels) != 1 or not len(labels) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Expected a non-empty vector of binary labels")
    return sklearn_confusion_matrix(y_true, y_pred, labels=[0, 1])


def compute_metrics(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred)
    counts = matrix.sum(axis=1)
    present = counts > 0
    return {
        "balanced_accuracy": float((matrix.diagonal()[present] / counts[present]).mean()),
        "accuracy": float(matrix.trace() / matrix.sum()),
        "confusion_matrix": matrix.tolist(),
    }


def balanced_accuracy(y_true, y_pred):
    return compute_metrics(y_true, y_pred)["balanced_accuracy"]


def accuracy(y_true, y_pred):
    return compute_metrics(y_true, y_pred)["accuracy"]
