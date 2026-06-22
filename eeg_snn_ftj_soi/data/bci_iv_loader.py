"""BCI Competition IV-style loader with a deterministic synthetic fallback."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BCIIvDataset:
    """EEG trials in ``(trials, channels, samples)`` format."""

    signals: np.ndarray
    labels: np.ndarray
    sampling_rate_hz: float
    subject_ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.signals.ndim != 3:
            raise ValueError("signals must have shape (trials, channels, samples)")
        if self.labels.shape != (self.signals.shape[0],):
            raise ValueError("labels must contain one integer per trial")
        if self.subject_ids is not None and self.subject_ids.shape != self.labels.shape:
            raise ValueError("subject_ids must contain one ID per trial")


def generate_synthetic_bci_iv(
    num_trials: int = 48,
    num_channels: int = 22,
    num_time_samples: int = 500,
    sampling_rate_hz: float = 250.0,
    num_classes: int = 4,
    seed: int = 42,
) -> BCIIvDataset:
    """Generate small class-dependent motor-imagery-like oscillatory EEG trials."""

    if min(num_trials, num_channels, num_time_samples, num_classes) <= 0:
        raise ValueError("synthetic dataset dimensions must be positive")
    rng = np.random.default_rng(seed)
    labels = np.arange(num_trials, dtype=int) % num_classes
    rng.shuffle(labels)
    time = np.arange(num_time_samples) / sampling_rate_hz
    signals = rng.normal(0.0, 0.45, (num_trials, num_channels, num_time_samples))
    class_frequencies = np.linspace(8.0, 26.0, num_classes)
    for trial, label in enumerate(labels):
        active = np.arange(label, num_channels, num_classes)
        phase = rng.uniform(0, 2 * np.pi, size=(active.size, 1))
        rhythm = np.sin(2 * np.pi * class_frequencies[label] * time + phase)
        envelope = np.hanning(num_time_samples)[None, :]
        signals[trial, active] += 1.2 * rhythm * envelope
    subject_ids = np.ones(num_trials, dtype=int)
    return BCIIvDataset(signals.astype(np.float32), labels, sampling_rate_hz, subject_ids)


def load_bci_iv_npz(path: str | Path) -> BCIIvDataset:
    """Load a lightweight user-prepared NPZ containing signals, labels, and metadata."""

    with np.load(Path(path), allow_pickle=False) as data:
        subject_ids = data["subject_ids"] if "subject_ids" in data else None
        sampling_rate = float(data["sampling_rate_hz"])
        return BCIIvDataset(data["signals"], data["labels"].astype(int), sampling_rate, subject_ids)


def load_or_generate(
    path: str | Path | None = None, source: str = "synthetic", **synthetic_kwargs: object
) -> BCIIvDataset:
    """Load an existing NPZ or generate fallback data when no path is supplied."""

    if source not in {"synthetic", "npz"}:
        raise ValueError("source must be 'synthetic' or 'npz'")
    if source == "npz" and (path is None or not Path(path).is_file()):
        raise FileNotFoundError("an existing NPZ path is required for source='npz'")
    return load_bci_iv_npz(path) if path is not None and Path(path).is_file() else generate_synthetic_bci_iv(**synthetic_kwargs)
