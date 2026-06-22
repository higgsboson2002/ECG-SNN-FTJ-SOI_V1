"""Stateful UP/DOWN level-crossing spike encoding."""

from dataclasses import dataclass

import numpy as np


def delta_modulation_encode(signals: np.ndarray, threshold: float = 0.35) -> np.ndarray:
    """Return ``2 * channels`` spike streams using adaptive level crossings."""

    values = np.asarray(signals, dtype=float)
    if values.ndim != 3:
        raise ValueError("signals must have shape (trials, channels, samples)")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    trials, channels, samples = values.shape
    up = np.zeros((trials, channels, samples), dtype=np.uint8)
    down = np.zeros_like(up)
    reference = values[..., 0].copy()
    for time in range(1, samples):
        difference = values[..., time] - reference
        up_now = difference >= threshold
        down_now = difference <= -threshold
        up[..., time] = up_now
        down[..., time] = down_now
        reference += threshold * up_now
        reference -= threshold * down_now
    return np.concatenate((up, down), axis=1)


@dataclass(frozen=True)
class DeltaModulationEncoder:
    threshold: float = 0.35

    def encode(self, signals: np.ndarray) -> np.ndarray:
        return delta_modulation_encode(signals, self.threshold)

