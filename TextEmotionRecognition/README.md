# Text Emotion Recognition Framework

This project is a PyTorch framework for text emotion recognition experiments.
It mirrors the structure of the speech emotion recognition project next to it, but
uses utterance text from IEMOCAP transcripts and MELD CSV files.

Supported datasets:

- `iemocap_text`
- `meld`

Implemented model families:

- `textcnn`
- `emonet_bilstm`
- `xlnet_bigru_att`

## Installation

```powershell
cd TextEmotionRecognition
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

XLNet training uses Hugging Face Transformers. The first XLNet run requires
internet access unless the model is already cached locally.

## Dataset Setup

Dataset paths and defaults live in `configs/datasets.yaml`.

Update these roots if needed:

- `datasets.iemocap_text.root`
- `datasets.meld.root`

IEMOCAP text uses the original layout:

```text
IEMOCAP_full_release/
  Session1/
  Session2/
  Session3/
  Session4/
  Session5/
```

MELD expects the official CSV files:

```text
MELD.Raw/
  train_sent_emo.csv
  dev_sent_emo.csv
  test_sent_emo.csv
```

## Common Commands

Train a TextCNN on IEMOCAP text:

```powershell
python train.py --config configs/iemocap/textcnn.yaml
```

Evaluate a saved checkpoint:

```powershell
python evaluate.py --config configs/iemocap/textcnn.yaml --checkpoint outputs/your_run/best.pt
```

Predict one text snippet:

```powershell
python predict.py --run_dir outputs/your_run --text "I am so happy today"
```

Preview a batch sweep:

```powershell
python run_experiments.py --batch_config configs/batch_baseline_matrix.yaml --dry_run
```

Run the Stage 1 model-selection tuning sweep:

```powershell
python run_experiments.py --batch_config configs/batch_top_model_tuning.yaml --skip_completed
python summarize_results.py --results_dir outputs
```

Run the Stage 2 winner fine-tuning sweep after reviewing
`outputs/candidate_leaderboard.csv`:

```powershell
python run_experiments.py --batch_config configs/batch_winner_finetune.yaml --skip_completed
python summarize_results.py --results_dir outputs
```

Summarize finished runs:

```powershell
python summarize_results.py --results_dir outputs
```

## Outputs

Each run writes a folder under `outputs/` with:

- `config_resolved.yaml`
- `env_info.json`
- `label_mapping.json`
- `split_info.json`
- `vocab.json` for non-transformer models
- `train_history.csv`
- `best.pt` (plus `last.pt` only when `training.save_last_checkpoint: true`)
- `evaluation/val` and `evaluation/test` metrics, predictions, and confusion matrices

The dataset label spaces are intentionally separate. IEMOCAP maps `exc` to
`happy`; MELD keeps its seven official emotion labels.
