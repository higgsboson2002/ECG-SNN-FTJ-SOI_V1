# EEG-SNN-FTJ-SOI Version 1

NumPy baseline for BCI Competition IV-style EEG motor-imagery classification using leaky integrate-and-fire neurons, local pair-based STDP, and winner-take-all decisions. Despite the repository name, Version 1 does not process ECG.

The default experiment uses a small synthetic EEG-like dataset, so no external dataset is required. Synthetic results validate the pipeline only and are not benchmark accuracy claims.

## Setup and checks

```powershell
python -m pip install -r requirements.txt
pytest
jupyter notebook notebooks/01_bci_iv_snn_baseline.ipynb
```

Raw BCI Competition IV data must remain under `data/raw/`, which is ignored. A user-prepared NPZ may contain `signals` (`trials, channels, samples`), integer `labels`, scalar `sampling_rate_hz`, and optional `subject_ids`.

The FTJ-STDP and SOI-LIF files are explicit placeholders. They do not contain fabricated or measured device parameters.
