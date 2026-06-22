import numpy as np

from eeg_snn_ftj_soi.encoding import delta_modulation_encode, rate_encode


def test_rate_encoding_output_shape_and_binary_values() -> None:
    signals = np.linspace(-1, 1, 60).reshape(2, 3, 10)
    spikes = rate_encode(signals, seed=1)
    assert spikes.shape == signals.shape
    assert set(np.unique(spikes)) <= {0, 1}


def test_delta_encoding_doubles_channels() -> None:
    signals = np.zeros((2, 3, 10))
    signals[..., 5:] = 1.0
    spikes = delta_modulation_encode(signals, threshold=0.25)
    assert spikes.shape == (2, 6, 10)
    assert spikes[:, :3].sum() > 0

