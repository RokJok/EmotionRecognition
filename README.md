# Speech Emotion Recognition Framework

This repository is a PyTorch framework for speech emotion recognition experiments.
It is set up for research work where you want:

- repeatable training runs
- clean saved outputs for later analysis
- a Streamlit dashboard for launching and comparing runs
- support for more than one dataset without rewriting the training pipeline

Right now the framework supports:

- `IEMOCAP`
- `Emo-DB`

Implemented model families:

- `cnn_lstm`
- `cnn_bilstm_attention`
- `cnn_transformer`

## What The Repo Contains

- `train.py`: train a model from a config
- `evaluate.py`: evaluate a saved checkpoint
- `predict.py`: run inference on one audio file
- `run_experiments.py`: run a config folder or a batch sweep
- `summarize_results.py`: build a comparison table from finished runs
- `dashboard.py`: start the Streamlit dashboard
- `configs/datasets.yaml`: dataset registry and dataset-specific defaults
- `configs/iemocap/*.yaml`: base model configs used by CLI and dashboard
- `src/data/`: dataset loading, manifests, feature extraction, splits
- `src/models/`: model definitions
- `src/training/`: trainer, evaluation, losses, metrics
- `src/dashboard/`: dashboard UI and charts
- `outputs/`: generated run folders and dashboard-generated configs

## Installation

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Dataset Setup

Dataset paths and dataset-specific defaults live in `configs/datasets.yaml`.

Update at least these fields to match your machine:

- `datasets.iemocap.root`
- `datasets.emodb.root`

The dataset registry also stores:

- display name
- label mapping
- class list
- default split mode
- selectable holdout groups for the dashboard

### IEMOCAP

The framework expects the original IEMOCAP structure, including the evaluation text files and session folders.

Useful layout:

```text
IEMOCAP/
  Session1/
  Session2/
  Session3/
  Session4/
  Session5/
```

The helper script below validates the layout and exports a manifest preview:

```powershell
python scripts/prepare_iemocap.py --config configs/iemocap/cnn_lstm.yaml --output manifests/iemocap_manifest.csv
```

### Emo-DB

Emo-DB only needs the `.wav` files in one root folder. The loader reads the filename format to extract:

- speaker ID
- text code
- emotion label
- utterance variant

Example filename:

```text
03a01Fa.wav
```

The `F` is mapped through `datasets.emodb.label_mapping` in the dataset registry.

## Common Workflows

### 1. Launch training from the dashboard

Start the dashboard:

```powershell
python -m streamlit run dashboard.py
```

The launcher lets you:

- choose a base model config
- choose the dataset
- choose the holdout group such as session or speaker
- override common hyperparameters
- use the default generated run name or type your own custom run name

### 2. Train from the command line

Train a single run:

```powershell
python train.py --config configs/iemocap/cnn_lstm.yaml
```

If you want to switch that config to Emo-DB, change `dataset.name` in the config to `emodb`. The dataset registry will fill in the rest.

### 3. Evaluate a saved checkpoint

```powershell
python evaluate.py --config configs/iemocap/cnn_lstm.yaml --checkpoint outputs/your_run/best.pt
```

### 4. Run inference on one audio file

```powershell
python predict.py --run_dir outputs/your_run --audio path/to/sample.wav
```

Optional chunked inference is also supported for longer clips:

```powershell
python predict.py --run_dir outputs/your_run --audio path/to/sample.wav --chunk_seconds 2.0 --hop_seconds 1.0 --rejection_threshold 0.45
```

### 5. Run multiple experiments

Run every config in a folder:

```powershell
python run_experiments.py --config_dir configs/iemocap
```

Run a predefined batch sweep:

```powershell
python run_experiments.py --batch_config configs/iemocap/batch_example.yaml
```

Run the first-pass baseline matrix across both datasets, all three model families, all held-out groups, and seed `42`:

```powershell
python run_experiments.py --batch_config configs/batch_baseline_matrix.yaml
```

Preview the generated commands without training:

```powershell
python run_experiments.py --batch_config configs/batch_baseline_matrix.yaml --dry_run
```

After the baseline matrix finishes, inspect `outputs/candidate_leaderboard.csv`. Pick the best validation-UAR candidate for each dataset, then edit `configs/batch_top_model_tuning.yaml`:

- set `enabled: true` for the dataset winner you want to tune
- change `base_config` to the winning model family
- edit `grid` to try the hyperparameters you care about

Then launch the tuning sweep:

```powershell
python run_experiments.py --batch_config configs/batch_top_model_tuning.yaml
```

Batch sweeps try every combination you define in `sweep.grid` or `top_model_sweeps.*.grid`. They do not automatically choose the next hyperparameters based on previous results.

### 6. Summarize finished runs

```powershell
python summarize_results.py --results_dir outputs
```

This writes:

- `outputs/comparison_summary.csv`: every evaluated run and split
- `outputs/candidate_leaderboard.csv`: candidates averaged across held-out groups, useful for picking top models by validation UAR

## Outputs

Each run gets its own folder inside `outputs/`.

Typical contents:

```text
outputs/
  your_run/
    config_resolved.yaml
    env_info.json
    label_mapping.json
    split_info.json
    run_status.json
    train_history.csv
    best.pt
    last.pt              # only with training.save_last_checkpoint: true
    logs/
      train.log
    evaluation/
      val/
      test/
```

Saved artifacts include:

- resolved config used for the run
- environment information
- split metadata
- per-epoch training history
- best and last checkpoints
- metrics as JSON and CSV
- per-class metrics
- predictions CSV
- confusion matrix image

## Dashboard Features

The dashboard is meant to be the main experiment control panel. It currently lets you:

- monitor active runs
- stop a run early from the UI
- inspect training curves for any recorded numeric history column
- inspect validation and test metrics for a run
- compare saved metrics across multiple runs and models
- filter which metrics are shown on the charts
- explore confusion matrices and per-class results
- launch new training runs
- run saved models on uploaded audio

## Config Notes

The most important config sections are:

- `dataset`
- `split`
- `features`
- `model`
- `optimizer`
- `scheduler`
- `training`
- `experiment`

Common fields you will change most often:

- `dataset.name`
- `split.test_group` or `split.test_session`
- `training.epochs`
- `training.batch_size`
- `optimizer.lr`
- `model.classifier_dropout`
- `model.hidden_size`
- `features.n_mels`
- `features.max_duration_seconds`

## Repo Hygiene

This repo generates a lot of local artifacts while you work. The important ones are:

- `outputs/`: training runs, metrics, checkpoints, dashboard-generated configs
- `manifests/`: optional exported manifest previews
- caches such as `__pycache__` and `.pytest_cache`

Only `outputs/` and `manifests/` can contain information you may want to keep. Cache folders can be deleted at any time.

## Troubleshooting

- If a dataset is not found, check the root path in `configs/datasets.yaml`.
- If the dashboard shows old behavior, refresh or restart Streamlit after pulling code changes.
- If GPU memory is tight, reduce `batch_size`, `hidden_size`, or `features.max_duration_seconds`.
- If metrics look misleading, choose hyperparameters using validation metrics rather than test metrics.

## Current Limitations

- Batch runs support matrix/grid sweeps, not automatic Bayesian hyperparameter optimization.
- Base model configs currently live under `configs/iemocap/` even though they can be reused for other datasets.
- The manifest helper script is only for IEMOCAP because that dataset needs structure validation.
