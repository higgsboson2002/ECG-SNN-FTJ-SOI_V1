import numpy as np

from eeg_snn_ftj_soi.snn import LIFNeuron, LIFParameters


def test_lif_fires_resets_and_respects_refractory_period() -> None:
    neuron = LIFNeuron(1, LIFParameters(spike_threshold=1.0, tau_m=10.0, refractory_time=2))
    assert neuron.step(np.array([1.1]))[0] == 1
    assert neuron.membrane[0] == neuron.parameters.reset_potential
    assert neuron.step(np.array([2.0]))[0] == 0
    assert neuron.step(np.array([2.0]))[0] == 0
    assert neuron.step(np.array([2.0]))[0] == 1

