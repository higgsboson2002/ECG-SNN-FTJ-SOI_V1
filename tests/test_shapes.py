import numpy as np

from eeg_snn_ftj_soi.snn import Module, NetworkParameters, Parameters


def test_snn_input_output_shape_consistency() -> None:
    parameters = Parameters(network=NetworkParameters(num_classes=2, output_neurons_per_class=2))
    model = Module(num_inputs=5, parameters=parameters)
    spikes = np.zeros((3, 5, 20), dtype=np.uint8)
    predictions = model.predict(spikes)
    assert predictions.shape == (3,)
    _, result = model.predict_trial(spikes[0], return_result=True)
    assert result.spikes.shape == (4, 20)

