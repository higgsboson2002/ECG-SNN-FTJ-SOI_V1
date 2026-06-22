# DEVELOPMENT_PLAN.md

# Development Plan: Nervos-Based EEG-SNN Framework for BCI Competition IV

## 1. Project Goal

This repository, `higgsboson2002/ECG-SNN-FTJ-SOI_V1`, will develop a Nervos-based spiking neural network (SNN) simulation framework for EEG classification. Although the repository name contains “ECG,” the first benchmark target of this project is EEG motor imagery classification using the BCI Competition IV dataset.

The long-term goal is to build a device-aware SNN simulation framework that can eventually incorporate experimentally extracted neuromorphic device characteristics. The framework will be designed around the following components:

* Nervos-based leaky integrate-and-fire (LIF) neuron dynamics
* Nervos-based spike-timing-dependent plasticity (STDP) learning
* EEGNet-compatible EEG data formatting conventions
* BCI Competition IV benchmark dataset support
* Future extension to ferroelectric tunnel junction (FTJ)-based STDP synapse models
* Future extension to SOI MOSFET-calibrated LIF neuron models

Version 1 must first implement a generic Nervos-compatible EEG-SNN baseline. FTJ-specific synaptic parameters and SOI MOSFET-specific neuron parameters will be added only after the baseline EEG-SNN pipeline is working and validated.

The first-stage objective is not to reproduce EEGNet as a convolutional neural network. EEGNet is used only as a reference for EEG dataset formatting, BCI-style workflow, notebook-based experiments, and benchmark compatibility.

---

## 2. Scope of Version 1

### 2.1 Included in Version 1

Version 1 must implement the following components:

* BCI Competition IV EEG dataset loader interface
* EEG preprocessing pipeline
* EEG-to-spike encoding module
* Nervos-style LIF neuron wrapper or adapter
* Nervos-style STDP synapse update
* Feed-forward SNN classifier
* Winner-take-all (WTA)-based output decision
* Jupyter notebook experiment
* Accuracy and confusion matrix output inside the notebook

The Version 1 implementation should focus on correctness, modularity, and compatibility with later device-aware extensions.

### 2.2 Excluded from Version 1

Version 1 must not include:

* Reward-modulated STDP (R-STDP)
* Surrogate gradient learning
* CNN or EEGNet model training
* End-to-end PyTorch SNN training
* Measured FTJ device data
* Measured SOI MOSFET device data
* Hardware energy estimation
* ECG dataset support

These exclusions are intentional. Version 1 is a baseline SNN framework for EEG classification, not a complete device-calibrated hardware simulator.

---

## 3. Dataset Policy

### 3.1 Benchmark Dataset

The benchmark dataset for Version 1 is the BCI Competition IV dataset, preferably BCI Competition IV 2a unless otherwise specified.

The loader should be designed to support BCI-style EEG motor imagery classification. The implementation must avoid hard-coding assumptions that prevent later extension to other BCI Competition IV subsets.

### 3.2 Expected Data Format

The expected EEG data format is:

```text
trials × channels × time_samples
```

Labels should be represented as integer class IDs.

The dataset loader should support:

* Subject-wise loading
* Train/test split support
* Optional subject-dependent evaluation mode
* Optional subject-independent evaluation mode

### 3.3 Raw Data Policy

Raw datasets must not be committed to GitHub.

The following paths must be ignored using `.gitignore`:

```text
data/raw/
data/processed/
results/
```

Large notebook outputs should also be excluded when necessary.

The repository should include only code, configuration files, documentation, lightweight synthetic examples, and small mock datasets if required for testing.

---

## 4. EEG Preprocessing

The EEG preprocessing pipeline must be configurable, not hard-coded.

The preprocessing module should support:

* Bandpass filtering
* Optional notch filtering
* Channel selection
* Epoch cropping
* Normalization
* Optional downsampling

The preprocessing module must output a NumPy array compatible with the SNN input encoder.

Recommended output format:

```text
num_trials × num_channels × num_time_samples
```

All preprocessing parameters should be controlled through configuration files or parameter objects rather than fixed directly inside the code.

Example configurable parameters:

```yaml
preprocessing:
  bandpass_low_hz: 4
  bandpass_high_hz: 40
  notch_hz: null
  selected_channels: null
  crop_start_sec: 0.0
  crop_end_sec: null
  normalize: true
  downsample_to_hz: null
```

---

## 5. Spike Encoding

The EEG-to-spike encoder converts continuous EEG signals into binary spike trains compatible with the Nervos-style SNN.

The encoder output shape must be:

```text
num_trials × num_input_neurons × num_time_steps
```

Version 1 must implement at least rate coding and delta modulation. Latency coding should be defined in the interface and may be implemented after the first baseline is stable.

### 5.1 Rate Coding

Rate coding converts normalized EEG amplitude, absolute amplitude, bandpower, or other feature magnitude into spike frequency.

Possible use cases:

* Amplitude-to-frequency conversion
* Bandpower-to-frequency conversion
* Channel-wise firing rate representation

The output spike probability or spike interval should be controlled by normalized feature magnitude.

### 5.2 Delta Modulation / Level-Crossing Coding

Delta modulation generates spikes based on temporal changes in the EEG signal.

Two spike channels may be generated per EEG channel:

* UP spike: generated when the signal increases beyond a positive threshold
* DOWN spike: generated when the signal decreases beyond a negative threshold

This method is recommended for preserving temporal changes in EEG signals.

Expected transformation:

```text
channels × time_samples
→
2 × channels × time_steps
```

If the original EEG has `C` channels, delta modulation may produce `2C` input neurons.

### 5.3 Latency Coding

Latency coding converts feature magnitude into spike timing.

A larger feature magnitude can be encoded as an earlier spike, while a smaller feature magnitude can be encoded as a later spike or no spike.

Latency coding is useful for sparse temporal encoding but is not mandatory for the first implementation milestone.

---

## 6. SNN Network Architecture

The baseline Version 1 network is:

```text
Input spike train → STDP synapse layer → LIF output neuron layer → WTA decision
```

The model must use a Nervos-style 2-layer feed-forward SNN.

### 6.1 Baseline Architecture

The first baseline should be structured as follows:

```text
Input neurons:
  EEG spike-encoded input neurons

Synapse layer:
  STDP-updated synaptic weight matrix

Output neurons:
  LIF neurons

Decision:
  Winner-take-all output selection
```

### 6.2 Configurable Network Parameters

The initial baseline must support:

* Configurable number of input neurons
* Configurable number of output neurons
* Class-wise output neuron allocation
* Configurable STDP parameters
* Configurable LIF parameters
* Configurable training duration
* Configurable refractory time
* Configurable membrane leak

Example configuration:

```yaml
network:
  num_classes: 4
  output_neurons_per_class: 10
  training_duration: 100
  use_wta: true

lif:
  resting_potential: 0.0
  reset_potential: 0.0
  spike_threshold: 1.0
  refractory_time: 5
  tau_m: 20.0

stdp:
  A_up: 0.8
  A_down: -0.3
  tau_up: 5.0
  tau_down: 5.0
  eta: 0.05
  min_weight: 0.001
  max_weight: 1.0
  past_window: 40
```

Hidden layers should not be added in Version 1 unless the code structure makes it easy to add them later.

---

## 7. Nervos Compatibility Requirements

The implementation must follow Nervos concepts and naming conventions as much as possible.

The framework should include or adapt the following Nervos-like components:

* `Parameters`-like configuration object or YAML equivalent
* `LIFNeuron`-style neuron object
* `Layer`-style synapse matrix
* `Module`-style train/test loop
* STDP update based on pre/post spike timing
* WTA competition during learning and inference

The code may either:

1. Import Nervos as a dependency, or
2. Reimplement a minimal Nervos-compatible subset if importing Nervos causes dependency issues.

If reimplementing a minimal subset, the code must preserve Nervos-like naming and logic for readability.

The implementation must not replace Nervos with unrelated SNN frameworks such as:

* snnTorch
* Brian2
* Norse
* BindsNET
* Lava
* SpykeTorch

The goal is to keep the SNN simulation logic aligned with Nervos.

---

## 8. Repository Structure

The proposed repository structure is:

```text
eeg_snn_ftj_soi/
  __init__.py

  data/
    __init__.py
    bci_iv_loader.py
    preprocessing.py
    dataset_utils.py

  encoding/
    __init__.py
    rate_coding.py
    delta_modulation.py
    latency_coding.py

  snn/
    __init__.py
    parameters.py
    lif_neuron.py
    stdp_synapse.py
    layer.py
    module.py
    wta.py

  device_models/
    __init__.py
    ftj_stdp.py
    soi_lif.py

  metrics/
    __init__.py
    classification.py
    plots.py

  notebooks/
    01_bci_iv_snn_baseline.ipynb

  configs/
    baseline_bci_iv.yaml
    ftj_placeholder.yaml
    soi_lif_placeholder.yaml

  tests/
    test_spike_encoding.py
    test_lif_neuron.py
    test_stdp_update.py
    test_shapes.py

  README.md
  DEVELOPMENT_PLAN.md
  requirements.txt
  .gitignore
```

### 8.1 Module Responsibilities

#### `data/`

Handles BCI Competition IV dataset loading and preprocessing.

* `bci_iv_loader.py`: dataset loading interface
* `preprocessing.py`: filtering, cropping, normalization, downsampling
* `dataset_utils.py`: train/test split, subject handling, label mapping

#### `encoding/`

Converts EEG signals into spike trains.

* `rate_coding.py`: rate-based EEG-to-spike conversion
* `delta_modulation.py`: UP/DOWN level-crossing spike encoding
* `latency_coding.py`: latency-based encoding interface

#### `snn/`

Implements the Nervos-style SNN core.

* `parameters.py`: configuration object
* `lif_neuron.py`: LIF neuron implementation
* `stdp_synapse.py`: STDP learning rule
* `layer.py`: synaptic weight matrix and output neuron layer
* `module.py`: train/test loop
* `wta.py`: WTA decision logic

#### `device_models/`

Reserved for future device-aware models.

* `ftj_stdp.py`: placeholder for future FTJ-STDP synapse model
* `soi_lif.py`: placeholder for future SOI MOSFET LIF neuron model

#### `metrics/`

Evaluation and visualization utilities.

* `classification.py`: accuracy, F1-score, confusion matrix
* `plots.py`: raster plot, membrane potential plot, confusion matrix plot

#### `notebooks/`

Notebook-based experiments and visualization.

#### `configs/`

YAML configuration files for baseline and future device-aware models.

#### `tests/`

Unit tests for shape consistency, encoding, LIF dynamics, and STDP update behavior.

---

## 9. Notebook Requirements

The first notebook must be:

```text
notebooks/01_bci_iv_snn_baseline.ipynb
```

The notebook should provide a complete baseline demonstration.

### 9.1 Notebook Workflow

The notebook should:

1. Load or mock BCI IV-style EEG data
2. Preprocess EEG data
3. Convert EEG to spike trains
4. Initialize a Nervos-style SNN
5. Train the network with STDP
6. Test the network with WTA decision
7. Display results

### 9.2 Required Notebook Outputs

The notebook must display:

* Input EEG example
* Spike raster example
* Membrane potential example
* Confusion matrix
* Accuracy
* Per-class F1-score

### 9.3 Synthetic Data Fallback

If the real BCI Competition IV dataset is not available, the notebook must run using a small synthetic EEG-like dataset to verify code execution.

The synthetic dataset should mimic the expected BCI IV shape:

```text
num_trials × num_channels × num_time_samples
```

The synthetic dataset does not need to produce meaningful scientific accuracy. Its purpose is only to validate that the pipeline runs end-to-end.

---

## 10. Future Device-Aware Extensions

Version 1 should include only placeholder configuration files for FTJ and SOI models. These device models must not be implemented using unsupported assumptions.

### 10.1 FTJ-STDP Synapse

Future `FTJ_STDP_Synapse` should support:

* Measured ΔG/G versus Δt lookup table
* Conductance quantization
* `Gmin` / `Gmax` normalization
* Cycle-to-cycle variation
* Device-to-device variation
* Read noise
* Endurance degradation

Expected future input format:

```csv
delta_t_ms,delta_g_norm
-50,-0.01
-40,-0.02
...
0,0.00
...
40,0.02
50,0.01
```

The measured lookup table should replace or modify the ideal exponential STDP curve.

### 10.2 SOI MOSFET LIF Neuron

Future `SOI_LIF_Neuron` should support:

* Measured firing threshold
* Measured reset potential
* Measured leak time constant
* Refractory period
* Firing frequency versus input current
* Neuron-to-neuron variation

Expected future configuration:

```yaml
soi_lif:
  firing_threshold: null
  reset_potential: null
  leak_time_constant: null
  refractory_period: null
  input_current_to_frequency_curve: null
  threshold_variation_sigma: null
```

The SOI model must be added only after experimental or simulation-based device parameters are available.

---

## 11. Acceptance Criteria

The first development milestone is complete when:

1. `DEVELOPMENT_PLAN.md` exists and clearly defines the project.
2. Repository structure is documented.
3. BCI IV data format is clearly specified.
4. Nervos-based SNN architecture is clearly specified.
5. EEG-to-spike encoding methods are clearly specified.
6. Version 1 exclusions are clearly listed.
7. Notebook-based experiment plan is included.
8. FTJ and SOI extensions are listed as future work, not implemented yet.

The next milestone after this document will be implementation of the Version 1 baseline.

---

## 12. Important Constraints

The following constraints must be followed strictly:

* Do not implement R-STDP in Version 1.
* Do not implement CNN or EEGNet training.
* Do not replace Nervos with snnTorch, Brian2, Norse, BindsNET, or other SNN frameworks.
* Do not use ECG data in Version 1.
* Do not commit raw BCI IV data.
* Do not make unsupported claims about accuracy.
* Keep the code and documentation modular so that FTJ and SOI device models can be inserted later.
* Prefer NumPy-based simulation for SNN logic unless Nervos import requires otherwise.
* Use Jupyter notebooks for result visualization.
* Keep the Markdown file technically detailed enough that the next Codex task can start implementation directly.

---

## 13. First Implementation Roadmap After This Plan

After `DEVELOPMENT_PLAN.md` is created, the next Codex task should implement the minimal runnable baseline in the following order:

1. Create repository structure.
2. Add `.gitignore`.
3. Add `requirements.txt`.
4. Add `configs/baseline_bci_iv.yaml`.
5. Implement synthetic BCI-style EEG dataset generator.
6. Implement preprocessing utilities.
7. Implement rate coding and delta modulation.
8. Implement Nervos-style `Parameters`, `LIFNeuron`, `Layer`, `Module`, and STDP update.
9. Implement WTA classification.
10. Implement classification metrics.
11. Create `notebooks/01_bci_iv_snn_baseline.ipynb`.
12. Verify that the notebook runs without real BCI IV data.

Version 1 should prioritize a working, interpretable baseline over high classification accuracy.
