"""Winner-take-all utilities for neuron and class decisions."""

import numpy as np


def winner_take_all(values: np.ndarray, eligible: np.ndarray | None = None) -> int:
    scores = np.asarray(values, dtype=float).copy()
    if scores.ndim != 1 or not scores.size:
        raise ValueError("values must be a non-empty one-dimensional array")
    if eligible is not None:
        mask = np.asarray(eligible, dtype=bool)
        if mask.shape != scores.shape or not mask.any():
            raise ValueError("eligible must select at least one value")
        scores[~mask] = -np.inf
    return int(np.argmax(scores))


def class_spike_counts(spike_counts: np.ndarray, num_classes: int, neurons_per_class: int) -> np.ndarray:
    counts = np.asarray(spike_counts)
    if counts.size != num_classes * neurons_per_class:
        raise ValueError("output neuron count does not match class allocation")
    return counts.reshape(num_classes, neurons_per_class).sum(axis=1)

