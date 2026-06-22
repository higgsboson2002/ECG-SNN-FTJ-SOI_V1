"""BCI-style EEG data loading, generation, and preprocessing."""

from .bci_iv_loader import BCIIvDataset, load_bci_iv_npz, load_or_generate
from .preprocessing import PreprocessingConfig, preprocess_eeg

__all__ = ["BCIIvDataset", "PreprocessingConfig", "load_bci_iv_npz", "load_or_generate", "preprocess_eeg"]

