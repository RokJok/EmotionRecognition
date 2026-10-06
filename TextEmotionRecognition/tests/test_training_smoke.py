from pathlib import Path
import subprocess
import sys

import pandas as pd
import yaml


def _write_tiny_meld(root: Path) -> None:
    root.mkdir(parents=True)
    splits = {
        "train_sent_emo.csv": [("I am delighted", "joy", 0), ("This is sad", "sadness", 1), ("So happy now", "joy", 2), ("I feel awful", "sadness", 3)],
        "dev_sent_emo.csv": [("Great news", "joy", 0), ("Bad news", "sadness", 1)],
        "test_sent_emo.csv": [("Wonderful day", "joy", 0), ("Terrible day", "sadness", 1)],
    }
    for filename, rows in splits.items():
        pd.DataFrame(
            [
                {
                    "Sr No.": index,
                    "Utterance": text,
                    "Speaker": "Speaker",
                    "Emotion": emotion,
                    "Sentiment": "positive" if emotion == "joy" else "negative",
                    "Dialogue_ID": 0,
                    "Utterance_ID": utterance_id,
                }
                for index, (text, emotion, utterance_id) in enumerate(rows)
            ]
        ).to_csv(root / filename, index=False)


def test_tiny_training_run_writes_evaluation_artifacts(tmp_path):
    dataset_root = tmp_path / "MELD.Raw"
    output_root = tmp_path / "outputs"
    config_path = tmp_path / "tiny_textcnn.yaml"
    _write_tiny_meld(dataset_root)
    config = {
        "experiment": {"run_name": "tiny_textcnn", "output_root": str(output_root), "seed": 7},
        "dataset": {"loader": "meld", "root": str(dataset_root), "classes": ["joy", "sadness"], "label_mapping": {"joy": "joy", "sadness": "sadness"}},
        "split": {"mode": "predefined", "split_field": "split", "train_value": "train", "val_value": "dev", "test_value": "test"},
        "text": {"backend": "simple", "lowercase": True, "max_length": 12, "min_freq": 1, "max_vocab_size": 100},
        "model": {"name": "textcnn", "embedding_dim": 8, "num_filters": 4, "filter_sizes": [2, 3], "classifier_dropout": 0.1},
        "optimizer": {"name": "adam", "lr": 0.01, "weight_decay": 0.0},
        "scheduler": {"name": "none"},
        "training": {"epochs": 1, "batch_size": 2, "num_workers": 0, "early_stopping_patience": 2, "early_stopping_metric": "uar", "gradient_clip": 1.0, "mixed_precision": False, "class_weights": None, "use_weighted_sampler": False},
        "logging": {"tensorboard": False},
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    subprocess.run([sys.executable, "train.py", "--config", str(config_path), "--device", "cpu"], check=True, cwd=Path(__file__).resolve().parents[1])
    run_dir = output_root / "tiny_textcnn"
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "vocab.json").exists()
    assert (run_dir / "evaluation" / "val" / "metrics.json").exists()
    assert (run_dir / "evaluation" / "test" / "predictions.csv").exists()
