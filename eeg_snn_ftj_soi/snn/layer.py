"""Feed-forward synapse matrix and LIF output layer."""

from dataclasses import dataclass

import numpy as np

from .lif_neuron import LIFNeuron
from .parameters import LIFParameters, STDPParameters
from .stdp_synapse import STDP
from .wta import winner_take_all


@dataclass(frozen=True)
class SimulationResult:
    spikes: np.ndarray
    membrane: np.ndarray

    @property
    def spike_counts(self) -> np.ndarray:
        return self.spikes.sum(axis=1)


class Layer:
    """Dense input-to-output synapses with LIF dynamics and optional STDP."""

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        lif_parameters: LIFParameters | None = None,
        stdp_parameters: STDPParameters | None = None,
        seed: int = 42,
        use_wta: bool = True,
    ) -> None:
        if num_inputs <= 0 or num_outputs <= 0:
            raise ValueError("layer dimensions must be positive")
        p = stdp_parameters or STDPParameters()
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.use_wta = use_wta
        rng = np.random.default_rng(seed)
        scale = 2.0 / max(1, num_inputs)
        self.weights = np.clip(rng.uniform(0.25 * scale, scale, (num_outputs, num_inputs)), p.min_weight, p.max_weight)
        self.neurons = LIFNeuron(num_outputs, lif_parameters)
        self.stdp = STDP(num_inputs, num_outputs, p)

    def reset_state(self) -> None:
        self.neurons.reset_state()
        self.stdp.reset_state()

    def run(
        self,
        input_spikes: np.ndarray,
        learn: bool = False,
        eligible_outputs: np.ndarray | None = None,
    ) -> SimulationResult:
        spikes_in = np.asarray(input_spikes, dtype=np.uint8)
        if spikes_in.ndim != 2 or spikes_in.shape[0] != self.num_inputs:
            raise ValueError("input_spikes must have shape (input_neurons, time_steps)")
        self.reset_state()
        output = np.zeros((self.num_outputs, spikes_in.shape[1]), dtype=np.uint8)
        membrane = np.zeros_like(output, dtype=float)
        for time in range(spikes_in.shape[1]):
            pre = spikes_in[:, time]
            current = self.weights @ pre
            post = self.neurons.step(current)
            if eligible_outputs is not None:
                post = post * np.asarray(eligible_outputs, dtype=np.uint8)
            if self.use_wta and post.sum() > 1:
                winner = winner_take_all(current, post.astype(bool))
                post.fill(0)
                post[winner] = 1
            output[:, time] = post
            membrane[:, time] = self.neurons.membrane
            if learn:
                self.stdp.update(self.weights, pre, post)
        return SimulationResult(output, membrane)
