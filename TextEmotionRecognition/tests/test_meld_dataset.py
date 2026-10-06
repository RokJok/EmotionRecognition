from pathlib import Path

import pandas as pd

from src.data.meld_dataset import build_meld_manifest, _resolve_meld_root


def _write_meld_csvs(root: Path) -> None:
    root.mkdir(parents=True)
    rows = [{"Sr No.": 1, "Utterance": "I am happy.", "Speaker": "Rachel", "Emotion": "joy", "Sentiment": "positive", "Dialogue_ID": 0, "Utterance_ID": 0}]
    for filename in ["train_sent_emo.csv", "dev_sent_emo.csv", "test_sent_emo.csv"]:
        pd.DataFrame(rows).to_csv(root / filename, index=False)


def test_meld_manifest_reads_official_split_csvs(tmp_path):
    root = tmp_path / "MELD.Raw"
    _write_meld_csvs(root)
    manifest = build_meld_manifest({"root": str(root), "classes": ["joy"], "label_mapping": {"joy": "joy"}})
    assert len(manifest) == 3
    assert {item["split"] for item in manifest} == {"train", "dev", "test"}


def test_meld_root_resolution_finds_nested_csvs(tmp_path):
    root = tmp_path / "MELD.Raw"
    nested = root / "raw"
    _write_meld_csvs(nested)
    resolved_root, csvs = _resolve_meld_root(str(root))
    assert resolved_root == root.resolve()
    assert csvs["train"].name == "train_sent_emo.csv"
