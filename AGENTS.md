# AGENTS.md

## Project Context

This repository develops a Nervos-based spiking neural network framework for EEG classification using the BCI Competition IV dataset.

Although the repository name contains `ECG`, Version 1 must focus only on EEG motor imagery classification.

Repository name:

```text
higgsboson2002/ECG-SNN-FTJ-SOI_V1
```

GitHub remote repository:

```text
https://github.com/higgsboson2002/ECG-SNN-FTJ-SOI_V1
```

Local Windows project path:

```text
C:\Users\DCLAB\OneDrive\고려대학교\OneDrive - 고려대학교\랩실\0. 실험 연구 자료\SNN_Nervos\ECG-SNN-FTJ-SOI_V1
```

The package name is:

```text
eeg_snn_ftj_soi
```

The main development specification is:

```text
DEVELOPMENT_PLAN.md
```

Always read `DEVELOPMENT_PLAN.md` before implementing or modifying code.

---

## GitHub Persistence Requirement

All created or modified code, notebooks, configuration files, tests, and documentation must be saved to the GitHub repository.

At the end of every implementation task, the working tree must be committed and pushed to GitHub unless the user explicitly says not to push.

If working in a Codex cloud environment, use the GitHub remote repository as the source of truth.

If working in the user's local Windows environment, use the local project path:

```text
C:\Users\DCLAB\OneDrive\고려대학교\OneDrive - 고려대학교\랩실\0. 실험 연구 자료\SNN_Nervos\ECG-SNN-FTJ-SOI_V1
```

If the local path is not accessible, do not assume it exists. Continue using the GitHub remote repository and clearly report that the local path was not accessible from the current execution environment.

---

## Required Git Workflow

Before making changes, check the repository state:

```bash
git status
git branch
git remote -v
```

If the remote is missing, set it to:

```bash
git remote add origin https://github.com/higgsboson2002/ECG-SNN-FTJ-SOI_V1.git
```

If the remote already exists but points to the wrong repository, update it:

```bash
git remote set-url origin https://github.com/higgsboson2002/ECG-SNN-FTJ-SOI_V1.git
```

For implementation tasks, use a task-specific branch when possible:

```bash
git checkout -b codex/<task-name>
```

Use concise branch names such as:

```text
codex/baseline-structure
codex/snn-core
codex/bci-loader
codex/notebook-baseline
codex/device-placeholders
```

After changes are made, run appropriate checks before committing.

Recommended checks:

```bash
python -m compileall eeg_snn_ftj_soi
pytest
```

If tests are not yet available, at minimum verify imports:

```bash
python -c "import eeg_snn_ftj_soi; print('import ok')"
```

Then commit and push:

```bash
git add .
git commit -m "<clear commit message>"
git push origin <current-branch>
```

If working directly on `main` is necessary, commit and push to `main` only after confirming that the user has allowed direct updates to `main`.

Prefer pull requests for non-trivial changes.

---

## Commit Message Rules

Use clear and specific commit messages.

Good examples:

```text
Add development plan and project instructions
Add baseline BCI IV data loader interface
Implement rate and delta spike encoders
Implement Nervos-style LIF neuron and STDP module
Add baseline EEG-SNN notebook
Add FTJ and SOI placeholder configs
```

Avoid vague messages such as:

```text
update
fix
changes
work
misc
```

---

## Push and PR Rules

Every completed coding task must end with one of the following outcomes:

1. Changes committed and pushed to the GitHub repository.
2. Pull request created or prepared.
3. If push is not possible, provide:

   * `git status`
   * current branch name
   * list of changed files
   * reason push failed
   * exact next command the user should run

Do not leave generated code only in the local working directory without committing it.

Do not leave important generated files only inside a notebook output or temporary folder.

---

## Core Design Rules

The SNN implementation must follow Nervos-style logic:

* LIF neuron dynamics
* STDP-based synaptic update
* Feed-forward SNN structure
* Winner-take-all output decision
* Configurable neuron, synapse, and training parameters
* NumPy-based simulation preferred

Do not replace the Nervos-style SNN logic with another SNN framework.

Do not use:

* snnTorch
* Brian2
* Norse
* BindsNET
* Lava
* surrogate gradient learning
* R-STDP
* CNN training
* EEGNet CNN architecture

EEGNet may only be used as a reference for EEG data formatting, BCI-style benchmarking, and notebook-style workflow.

---

## Version 1 Scope

Version 1 should implement:

* BCI Competition IV-style EEG data interface
* Synthetic EEG-like fallback dataset
* EEG preprocessing utilities
* Rate coding
* Delta modulation / level-crossing spike encoding
* Nervos-style LIF neuron
* Nervos-style STDP update
* Feed-forward SNN classifier
* WTA-based decision logic
* Classification metrics
* Jupyter notebook experiment

Version 1 should not implement:

* FTJ measured device model
* SOI MOSFET measured device model
* ECG dataset support
* hardware energy estimation
* claims about final benchmark-level accuracy

FTJ and SOI models should remain placeholder modules/configs only.

---

## Dataset Rules

Do not commit raw BCI Competition IV data.

The following paths must remain ignored:

```text
data/raw/
data/processed/
results/
```

The notebook must run even without real BCI IV data by using a small synthetic EEG-like dataset.

Expected EEG data shape:

```text
num_trials × num_channels × num_time_samples
```

Expected spike train shape:

```text
num_trials × num_input_neurons × num_time_steps
```

Large raw datasets, generated processed datasets, temporary files, and heavy results must not be committed.

---

## Coding Style

Use Python 3.

Prefer clear, modular, research-readable code over overly optimized code.

Use type hints where practical.

Keep functions small and testable.

Avoid hard-coded experimental parameters when they can be placed in YAML configs.

Use NumPy for SNN simulation logic unless there is a clear reason otherwise.

Use scikit-learn only for metrics, splitting, or utility functions.

Use matplotlib for plots.

Do not introduce unnecessary dependencies.

---

## Notebook Rules

The first notebook must be:

```text
notebooks/01_bci_iv_snn_baseline.ipynb
```

The notebook should demonstrate:

* loading or generating EEG-like data
* preprocessing
* spike encoding
* SNN initialization
* STDP training
* WTA inference
* EEG signal example plot
* spike raster plot
* membrane potential plot
* confusion matrix
* accuracy
* per-class F1-score

The notebook must be runnable without external raw data.

Do not commit large notebook outputs if they make the repository unnecessarily heavy.

---

## Testing Rules

Add basic tests for:

* spike encoding output shapes
* LIF neuron firing/reset behavior
* STDP weight update direction
* SNN input/output shape consistency

Do not require real BCI IV data for tests.

Before committing, run:

```bash
pytest
```

If tests are not yet implemented, run at least:

```bash
python -m compileall eeg_snn_ftj_soi
python -c "import eeg_snn_ftj_soi; print('import ok')"
```

If a check fails, fix it before committing unless the task explicitly asks for a partial checkpoint.

---

## Documentation Rules

Update `README.md` when adding runnable commands.

Document assumptions clearly.

Do not claim benchmark-level accuracy unless verified with the real BCI Competition IV dataset.

Mark FTJ and SOI device-aware parts as future extensions until measured data is provided.

When adding new modules, include short docstrings explaining their research purpose.

---

## Device-Aware Extension Rules

FTJ and SOI device models are future extensions.

Do not invent measured FTJ or SOI parameters.

Do not add fabricated device data.

Placeholder files may be created for:

```text
device_models/ftj_stdp.py
device_models/soi_lif.py
configs/ftj_placeholder.yaml
configs/soi_lif_placeholder.yaml
```

These files must clearly state that measured device parameters are not included in Version 1.

Future FTJ-STDP support should include:

* measured ΔG/G versus Δt lookup table
* conductance quantization
* Gmin/Gmax normalization
* cycle-to-cycle variation
* device-to-device variation
* read noise
* endurance degradation

Future SOI MOSFET LIF support should include:

* measured firing threshold
* measured reset potential
* measured leak time constant
* refractory period
* firing frequency versus input current
* neuron-to-neuron variation

---

## Local Environment Notes

The user's intended local working directory is:

```text
C:\Users\DCLAB\OneDrive\고려대학교\OneDrive - 고려대학교\랩실\0. 실험 연구 자료\SNN_Nervos\ECG-SNN-FTJ-SOI_V1
```

When working locally on Windows, use PowerShell-compatible commands when possible.

Example local setup:

```powershell
cd "C:\Users\DCLAB\OneDrive\고려대학교\OneDrive - 고려대학교\랩실\0. 실험 연구 자료\SNN_Nervos\ECG-SNN-FTJ-SOI_V1"
git status
git remote -v
```

If cloning is required:

```powershell
cd "C:\Users\DCLAB\OneDrive\고려대학교\OneDrive - 고려대학교\랩실\0. 실험 연구 자료\SNN_Nervos"
git clone https://github.com/higgsboson2002/ECG-SNN-FTJ-SOI_V1.git
cd ECG-SNN-FTJ-SOI_V1
```

If the repository already exists locally, do not clone over it. Check status first.

---

## Security and Data Handling

Do not commit:

* GitHub tokens
* API keys
* credentials
* local environment secrets
* raw BCI Competition IV data
* large binary datasets
* private experimental data unless explicitly requested

Do not write secrets into notebooks, config files, or logs.

Use environment variables for credentials if needed, but Version 1 should not require credentials.

---

## Final Response Requirements After Each Task

After completing a task, summarize:

* files created
* files modified
* tests or checks performed
* commit hash if available
* branch name
* whether changes were pushed to GitHub
* any assumptions or limitations

If GitHub push failed, provide the exact reason and the exact command the user should run next.
