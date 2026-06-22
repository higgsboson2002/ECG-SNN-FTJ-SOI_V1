"""Latency encoder interface reserved for optional Version 1 experiments."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatencyEncoder:
    """Encode one normalized feature value per neuron as one spike latency."""

    num_steps: int = 100
    minimum_activity: float = 0.0

    def encode(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=float)
        if values.ndim != 2:
            raise ValueError("features must have shape (trials, neurons)")
        normalized = np.clip(values, 0.0, 1.0)
        spikes = np.zeros((*values.shape, self.num_steps), dtype=np.uint8)
        active = normalized > self.minimum_activity
        trial, neuron = np.nonzero(active)
        times = np.rint((1.0 - normalized[trial, neuron]) * (self.num_steps - 1)).astype(int)
        spikes[trial, neuron, times] = 1
        return spikes
