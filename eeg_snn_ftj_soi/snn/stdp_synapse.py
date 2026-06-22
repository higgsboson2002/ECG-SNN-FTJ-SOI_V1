"""Local pair-based spike-timing-dependent plasticity."""

import numpy as np

from .parameters import STDPParameters


class STDP:
    """Exponential pre/post trace STDP with bounded synaptic weights."""

    def __init__(self, num_inputs: int, num_outputs: int, parameters: STDPParameters | None = None) -> None:
        self.parameters = parameters or STDPParameters()
        if self.parameters.tau_up <= 0 or self.parameters.tau_down <= 0:
            raise ValueError("STDP time constants must be positive")
        if self.parameters.past_window <= 0:
            raise ValueError("past_window must be positive")
        if self.parameters.min_weight > self.parameters.max_weight:
            raise ValueError("min_weight cannot exceed max_weight")
        self.pre_trace = np.zeros(num_inputs, dtype=float)
        self.post_trace = np.zeros(num_outputs, dtype=float)
        self.pre_age = np.full(num_inputs, self.parameters.past_window, dtype=int)
        self.post_age = np.full(num_outputs, self.parameters.past_window, dtype=int)

    def reset_state(self) -> None:
        self.pre_trace.fill(0.0)
        self.post_trace.fill(0.0)
        self.pre_age.fill(self.parameters.past_window)
        self.post_age.fill(self.parameters.past_window)

    def update(self, weights: np.ndarray, pre_spikes: np.ndarray, post_spikes: np.ndarray) -> np.ndarray:
        """Apply LTD on pre-spike arrival and LTP on post-spike emission."""

        pre = np.asarray(pre_spikes, dtype=float)
        post = np.asarray(post_spikes, dtype=float)
        if weights.shape != (post.size, pre.size):
            raise ValueError("weights must have shape (outputs, inputs)")
        p = self.parameters
        self.pre_trace *= np.exp(-1.0 / p.tau_up)
        self.post_trace *= np.exp(-1.0 / p.tau_down)
        self.pre_age += 1
        self.post_age += 1
        self.pre_trace[self.pre_age >= p.past_window] = 0.0
        self.post_trace[self.post_age >= p.past_window] = 0.0
        delta = p.eta * (
            p.A_up * np.outer(post, self.pre_trace)
            + p.A_down * np.outer(self.post_trace, pre)
        )
        weights += delta
        np.clip(weights, p.min_weight, p.max_weight, out=weights)
        self.pre_trace += pre
        self.post_trace += post
        self.pre_age[pre.astype(bool)] = 0
        self.post_age[post.astype(bool)] = 0
        return delta
