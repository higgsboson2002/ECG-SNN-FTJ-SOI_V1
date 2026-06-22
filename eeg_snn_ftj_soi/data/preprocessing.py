"""Configurable NumPy/SciPy preprocessing for epoched EEG signals."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly


@dataclass(frozen=True)
class PreprocessingConfig:
    bandpass_low_hz: float | None = 4.0
    bandpass_high_hz: float | None = 40.0
    notch_hz: float | None = None
    selected_channels: tuple[int, ...] | None = None
    crop_start_sec: float = 0.0
    crop_end_sec: float | None = None
    normalize: bool = True
    downsample_to_hz: float | None = None
    filter_order: int = 4


def _validate(signals: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    values = np.asarray(signals, dtype=float)
    if values.ndim != 3:
        raise ValueError("signals must have shape (trials, channels, samples)")
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    return values


def preprocess_eeg(
    signals: np.ndarray, sampling_rate_hz: float, config: PreprocessingConfig
) -> tuple[np.ndarray, float]:
    """Filter, select, crop, normalize, and optionally resample EEG epochs."""

    eeg = _validate(signals, sampling_rate_hz).copy()
    nyquist = sampling_rate_hz / 2.0
    if config.bandpass_low_hz is not None or config.bandpass_high_hz is not None:
        low = config.bandpass_low_hz
        high = config.bandpass_high_hz
        if low is not None and high is not None and not 0 < low < high < nyquist:
            raise ValueError("bandpass cutoffs must satisfy 0 < low < high < Nyquist")
        cutoff = [low / nyquist, high / nyquist] if low is not None and high is not None else (low or high) / nyquist
        kind = "bandpass" if low is not None and high is not None else ("highpass" if low is not None else "lowpass")
        b, a = butter(config.filter_order, cutoff, btype=kind)
        eeg = filtfilt(b, a, eeg, axis=-1)
    if config.notch_hz is not None:
        if not 0 < config.notch_hz < nyquist:
            raise ValueError("notch_hz must lie below Nyquist")
        b, a = iirnotch(config.notch_hz, 30.0, fs=sampling_rate_hz)
        eeg = filtfilt(b, a, eeg, axis=-1)
    if config.selected_channels is not None:
        eeg = eeg[:, list(config.selected_channels), :]
    start = round(config.crop_start_sec * sampling_rate_hz)
    end = round(config.crop_end_sec * sampling_rate_hz) if config.crop_end_sec is not None else eeg.shape[-1]
    if start < 0 or end <= start or end > eeg.shape[-1]:
        raise ValueError("invalid epoch crop interval")
    eeg = eeg[..., start:end]
    output_rate = sampling_rate_hz
    if config.downsample_to_hz is not None and config.downsample_to_hz != sampling_rate_hz:
        target = config.downsample_to_hz
        if not 0 < target < sampling_rate_hz:
            raise ValueError("downsample_to_hz must be positive and lower than the input rate")
        from fractions import Fraction

        ratio = Fraction(target / sampling_rate_hz).limit_denominator(1000)
        eeg = resample_poly(eeg, ratio.numerator, ratio.denominator, axis=-1)
        output_rate = float(target)
    if config.normalize:
        mean = eeg.mean(axis=-1, keepdims=True)
        std = eeg.std(axis=-1, keepdims=True)
        eeg = (eeg - mean) / np.maximum(std, 1e-8)
    return eeg.astype(np.float32), output_rate

