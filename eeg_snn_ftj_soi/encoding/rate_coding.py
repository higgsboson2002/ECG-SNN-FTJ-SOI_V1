"""Bernoulli rate coding for normalized EEG magnitude."""

from dataclasses import dataclass

import numpy as np


def rate_encode(
    signals: np.ndarray,
    max_probability: float = 0.25,
    seed: int | None = None,
    absolute: bool = True,
) -> np.ndarray:
    """Encode EEG into binary spikes with shape ``(trials, channels, time)``."""

    values = np.asarray(signals, dtype=float)
    if values.ndim != 3:
        raise ValueError("signals must have shape (trials, channels, samples)")
    if not 0 <= max_probability <= 1:
        raise ValueError("max_probability must lie in [0, 1]")
    values = np.abs(values) if absolute else values
    minimum = values.min(axis=-1, keepdims=True)
    span = values.max(axis=-1, keepdims=True) - minimum
    normalized = (values - minimum) / np.maximum(span, 1e-12)
    return (np.random.default_rng(seed).random(values.shape) < normalized * max_probability).astype(np.uint8)


@dataclass(frozen=True)
class RateEncoder:
    max_probability: float = 0.25
    seed: int | None = None
    absolute: bool = True

    def encode(self, signals: np.ndarray) -> np.ndarray:
        return rate_encode(signals, self.max_probability, self.seed, self.absolute)

