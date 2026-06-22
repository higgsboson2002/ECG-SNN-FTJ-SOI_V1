"""EEG-to-spike encoders."""

from .delta_modulation import DeltaModulationEncoder, delta_modulation_encode
from .latency_coding import LatencyEncoder
from .rate_coding import RateEncoder, rate_encode

__all__ = ["DeltaModulationEncoder", "LatencyEncoder", "RateEncoder", "delta_modulation_encode", "rate_encode"]

