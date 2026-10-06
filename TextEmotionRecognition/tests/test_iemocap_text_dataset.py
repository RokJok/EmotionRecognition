from pathlib import Path

import pytest

from src.data.iemocap_text_dataset import build_iemocap_text_manifest, _resolve_iemocap_text_root


def _write_iemocap_files(root: Path) -> None:
    session = root / "Session1"
    emo_dir = session / "dialog" / "EmoEvaluation"
    trans_dir = session / "dialog" / "transcriptions"
    emo_dir.mkdir(parents=True)
    trans_dir.mkdir(parents=True)
    (emo_dir / "Ses01F_impro01.txt").write_text(
        "\n".join(
            [
                "% [START_TIME - END_TIME] TURN_NAME EMOTION [V, A, D]",
                "[6.2901 - 8.2357]\tSes01F_impro01_F000\tneu\t[2.5000, 2.5000, 2.5000]",
                "[8.3000 - 9.1000]\tSes01F_impro01_M000\tang\t[1.0000, 4.0000, 3.0000]",
            ]
        ),
        encoding="utf-8",
    )
    (trans_dir / "Ses01F_impro01.txt").write_text(
        "\n".join(
            [
                "Ses01F_impro01_F000 [006.2901-008.2357]: Excuse me.",
                "Ses01F_impro01_M000 [008.3000-009.1000]: Stop that now!",
            ]
        ),
        encoding="utf-8",
    )


def test_iemocap_text_manifest_joins_emotions_and_transcripts(tmp_path):
    dataset_root = tmp_path / "IEMOCAP_full_release"
    _write_iemocap_files(dataset_root)
    manifest = build_iemocap_text_manifest({"root": str(dataset_root), "classes": ["angry", "neutral"], "label_mapping": {"ang": "angry", "neu": "neutral"}})
    assert len(manifest) == 2
    assert manifest[0]["text"] == "Excuse me."
    assert manifest[0]["label_name"] == "neutral"
    assert manifest[1]["speaker"] == "M"


def test_iemocap_text_root_resolution_reports_checked_paths(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        _resolve_iemocap_text_root("missing_iemocap", project_root=tmp_path)
    assert "Checked:" in str(excinfo.value)
