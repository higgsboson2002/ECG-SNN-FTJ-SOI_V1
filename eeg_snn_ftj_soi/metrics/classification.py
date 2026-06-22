"""Typed scikit-learn classification metrics for the EEG-SNN baseline."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    per_class_f1: np.ndarray
    confusion_matrix: np.ndarray


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> ClassificationMetrics:
    labels = np.arange(num_classes)
    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        per_class_f1=f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
        confusion_matrix=confusion_matrix(y_true, y_pred, labels=labels),
    )

