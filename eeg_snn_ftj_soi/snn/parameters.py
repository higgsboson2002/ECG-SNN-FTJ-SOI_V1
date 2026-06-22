"""Typed parameter objects corresponding to the baseline YAML configuration."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LIFParameters:
    resting_potential: float = 0.0
    reset_potential: float = 0.0
    spike_threshold: float = 1.0
    refractory_time: int = 3
    tau_m: float = 20.0
    dt: float = 1.0


@dataclass(frozen=True)
class STDPParameters:
    A_up: float = 0.8
    A_down: float = -0.3
    tau_up: float = 5.0
    tau_down: float = 5.0
    eta: float = 0.01
    min_weight: float = 0.001
    max_weight: float = 1.0
    past_window: int = 40


@dataclass(frozen=True)
class NetworkParameters:
    num_classes: int = 4
    output_neurons_per_class: int = 2
    use_wta: bool = True

    @property
    def num_output_neurons(self) -> int:
        return self.num_classes * self.output_neurons_per_class


@dataclass(frozen=True)
class Parameters:
    """Container for network, neuron, and plasticity parameters."""

    seed: int = 42
    network: NetworkParameters = field(default_factory=NetworkParameters)
    lif: LIFParameters = field(default_factory=LIFParameters)
    stdp: STDPParameters = field(default_factory=STDPParameters)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Parameters":
        with Path(path).open("r", encoding="utf-8") as stream:
            values = yaml.safe_load(stream) or {}
        return cls(
            seed=int(values.get("seed", 42)),
            network=NetworkParameters(**values.get("network", {})),
            lif=LIFParameters(**values.get("lif", {})),
            stdp=STDPParameters(**values.get("stdp", {})),
            raw=values,
        )

