"""Evaluation metrics used by the manuscript."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def chance_corrected_balanced_accuracy(value: float | np.ndarray, n_classes: int) -> float | np.ndarray:
    chance = 1.0 / n_classes
    return (np.asarray(value) - chance) / (1.0 - chance)
