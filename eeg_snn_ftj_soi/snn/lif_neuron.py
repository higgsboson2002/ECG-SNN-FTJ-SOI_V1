"""Vectorized leaky integrate-and-fire neuron population."""

import numpy as np

from .parameters import LIFParameters


class LIFNeuron:
    """Nervos-style LIF state with hard reset and discrete refractory steps."""

    def __init__(self, size: int, parameters: LIFParameters | None = None) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        self.size = size
        self.parameters = parameters or LIFParameters()
        if self.parameters.tau_m <= 0 or self.parameters.dt <= 0:
            raise ValueError("tau_m and dt must be positive")
        if self.parameters.refractory_time < 0:
            raise ValueError("refractory_time cannot be negative")
        self.membrane = np.full(size, self.parameters.resting_potential, dtype=float)
        self.refractory = np.zeros(size, dtype=int)

    def reset_state(self) -> None:
        self.membrane.fill(self.parameters.resting_potential)
        self.refractory.fill(0)

    def step(self, input_current: np.ndarray | float) -> np.ndarray:
        current = np.broadcast_to(np.asarray(input_current, dtype=float), (self.size,))
        refractory = self.refractory > 0
        self.refractory[refractory] -= 1
        active = ~refractory
        leak = (self.parameters.resting_potential - self.membrane[active]) / self.parameters.tau_m
        self.membrane[active] += self.parameters.dt * (leak + current[active])
        spikes = active & (self.membrane >= self.parameters.spike_threshold)
        self.membrane[spikes] = self.parameters.reset_potential
        self.refractory[spikes] = self.parameters.refractory_time
        return spikes.astype(np.uint8)
