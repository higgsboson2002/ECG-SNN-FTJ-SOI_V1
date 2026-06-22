"""Matplotlib plots used by the baseline notebook."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


def plot_eeg(signal: np.ndarray, sampling_rate_hz: float, channel: int = 0, ax: Axes | None = None) -> Axes:
    ax = ax or plt.subplots(figsize=(9, 3))[1]
    time = np.arange(signal.shape[-1]) / sampling_rate_hz
    ax.plot(time, signal[channel], linewidth=0.9)
    ax.set(xlabel="Time (s)", ylabel="Amplitude (a.u.)", title=f"EEG channel {channel}")
    return ax


def plot_spike_raster(spikes: np.ndarray, ax: Axes | None = None) -> Axes:
    ax = ax or plt.subplots(figsize=(9, 3))[1]
    neurons, times = np.nonzero(spikes)
    ax.scatter(times, neurons, s=4, marker="|")
    ax.set(xlabel="Time step", ylabel="Input neuron", title="Spike raster")
    return ax


def plot_membrane_potential(membrane: np.ndarray, neuron: int = 0, threshold: float | None = None, ax: Axes | None = None) -> Axes:
    ax = ax or plt.subplots(figsize=(9, 3))[1]
    ax.plot(membrane[neuron], linewidth=0.9)
    if threshold is not None:
        ax.axhline(threshold, color="tab:red", linestyle="--", label="threshold")
        ax.legend()
    ax.set(xlabel="Time step", ylabel="Potential", title=f"Output neuron {neuron} membrane potential")
    return ax


def plot_confusion_matrix(matrix: np.ndarray, class_names: list[str] | None = None, ax: Axes | None = None) -> Axes:
    ax = ax or plt.subplots(figsize=(5, 4))[1]
    image = ax.imshow(matrix, cmap="Blues")
    names = class_names or [str(i) for i in range(matrix.shape[0])]
    ax.set(xticks=np.arange(len(names)), yticks=np.arange(len(names)), xticklabels=names, yticklabels=names, xlabel="Predicted", ylabel="True", title="Confusion matrix")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, int(matrix[row, column]), ha="center", va="center")
    ax.figure.colorbar(image, ax=ax)
    return ax

