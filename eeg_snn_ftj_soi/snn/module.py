"""Nervos-style train and inference loop for the feed-forward SNN."""

import numpy as np

from .layer import Layer, SimulationResult
from .parameters import Parameters
from .wta import class_spike_counts, winner_take_all


class Module:
    """Class-allocated STDP training and WTA inference module."""

    def __init__(self, num_inputs: int, parameters: Parameters | None = None) -> None:
        self.parameters = parameters or Parameters()
        network = self.parameters.network
        self.layer = Layer(
            num_inputs,
            network.num_output_neurons,
            self.parameters.lif,
            self.parameters.stdp,
            self.parameters.seed,
            network.use_wta,
        )

    def _class_mask(self, label: int) -> np.ndarray:
        network = self.parameters.network
        if not 0 <= label < network.num_classes:
            raise ValueError("label is outside configured class range")
        mask = np.zeros(network.num_output_neurons, dtype=bool)
        start = label * network.output_neurons_per_class
        mask[start : start + network.output_neurons_per_class] = True
        return mask

    def fit(self, spike_trains: np.ndarray, labels: np.ndarray, epochs: int = 1) -> "Module":
        spikes = np.asarray(spike_trains, dtype=np.uint8)
        labels = np.asarray(labels, dtype=int)
        if spikes.ndim != 3 or labels.shape != (spikes.shape[0],):
            raise ValueError("expected spikes (trials, inputs, time) and one label per trial")
        rng = np.random.default_rng(self.parameters.seed)
        for _ in range(epochs):
            for index in rng.permutation(len(labels)):
                self.layer.run(spikes[index], learn=True, eligible_outputs=self._class_mask(int(labels[index])))
        return self

    def predict_trial(self, spike_train: np.ndarray, return_result: bool = False) -> int | tuple[int, SimulationResult]:
        result = self.layer.run(spike_train, learn=False)
        network = self.parameters.network
        class_counts = class_spike_counts(result.spike_counts, network.num_classes, network.output_neurons_per_class)
        prediction = winner_take_all(class_counts)
        return (prediction, result) if return_result else prediction

    def predict(self, spike_trains: np.ndarray) -> np.ndarray:
        spikes = np.asarray(spike_trains, dtype=np.uint8)
        if spikes.ndim != 3 or spikes.shape[1] != self.layer.num_inputs:
            raise ValueError("spike_trains must have shape (trials, inputs, time)")
        return np.asarray([self.predict_trial(trial) for trial in spikes], dtype=int)
