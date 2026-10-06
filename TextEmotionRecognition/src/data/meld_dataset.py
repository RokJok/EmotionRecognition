from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_FILES = {
    "train": "train_sent_emo.csv",
    "dev": "dev_sent_emo.csv",
    "test": "test_sent_emo.csv",
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _candidate_meld_roots(configured_root: str | Path, project_root: Path | None = None) -> list[Path]:
    project_root = project_root or _project_root()
    workspace_root = project_root.parent
    configured_root = Path(configured_root).expanduser()
    candidates = [configured_root]
    if not configured_root.is_absolute():
        candidates.extend([project_root / configured_root, workspace_root / configured_root, workspace_root / configured_root.name])
    candidates.extend(
        [
            project_root / "MELD.Raw",
            project_root / "MELD",
            project_root / "data" / "MELD",
            workspace_root / "MELD.Raw",
            workspace_root / "MELD",
            workspace_root / "data" / "MELD",
        ]
    )
    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve(strict=False))
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)
    return unique_candidates


def _find_csvs(root: Path) -> dict[str, Path] | None:
    if not root.is_dir():
        return None
    direct = {split: root / filename for split, filename in REQUIRED_FILES.items()}
    if all(path.exists() for path in direct.values()):
        return {split: path.resolve() for split, path in direct.items()}
    found: dict[str, Path] = {}
    for split, filename in REQUIRED_FILES.items():
        matches = sorted(root.rglob(filename))
        if matches:
            found[split] = matches[0].resolve()
    if set(found) == set(REQUIRED_FILES):
        return found
    return None


def _resolve_meld_root(configured_root: str | Path, project_root: Path | None = None) -> tuple[Path, dict[str, Path]]:
    candidates = _candidate_meld_roots(configured_root, project_root=project_root)
    existing_but_invalid: list[Path] = []
    for candidate in candidates:
        csvs = _find_csvs(candidate)
        if csvs is not None:
            return candidate.resolve(), csvs
        if candidate.exists():
            existing_but_invalid.append(candidate.resolve())
    checked_locations = ", ".join(str(path.resolve(strict=False)) for path in candidates)
    detail = f" Checked: {checked_locations}."
    if existing_but_invalid:
        detail += " Existing paths without all MELD sent_emo CSV files: " + ", ".join(str(path) for path in existing_but_invalid)
    raise FileNotFoundError(f"MELD root does not contain train/dev/test sent_emo CSV files: {configured_root}.{detail}")


def _column(row, name: str, default=None):
    return row[name] if name in row and not pd.isna(row[name]) else default


def build_meld_manifest(dataset_config: dict) -> list[dict]:
    _, csvs = _resolve_meld_root(dataset_config["root"])
    label_mapping = {str(key).strip().lower(): value for key, value in dataset_config["label_mapping"].items()}
    classes = list(dataset_config["classes"])
    class_to_id = {name: index for index, name in enumerate(classes)}
    manifest: list[dict] = []
    for split_name, csv_path in csvs.items():
        frame = pd.read_csv(csv_path)
        for row_index, row in frame.iterrows():
            raw_label = str(_column(row, "Emotion", "")).strip().lower()
            target_label = label_mapping.get(raw_label)
            if target_label is None or target_label not in class_to_id:
                continue
            dialogue_id = _column(row, "Dialogue_ID", "")
            utterance_index = _column(row, "Utterance_ID", row_index)
            manifest.append(
                {
                    "utterance_id": f"{split_name}_dia{dialogue_id}_utt{utterance_index}",
                    "text": str(_column(row, "Utterance", "")).strip(),
                    "raw_label": raw_label,
                    "label_name": target_label,
                    "label_id": class_to_id[target_label],
                    "split": split_name,
                    "speaker": _column(row, "Speaker"),
                    "sentiment": _column(row, "Sentiment"),
                    "dialogue_id": dialogue_id,
                    "utterance_index": utterance_index,
                    "season": _column(row, "Season"),
                    "episode": _column(row, "Episode"),
                    "start_time": _column(row, "StartTime"),
                    "end_time": _column(row, "EndTime"),
                    "source_csv": str(csv_path),
                }
            )
    if not manifest:
        raise RuntimeError("No usable MELD utterances were found. Check dataset.root and label mapping.")
    return manifest
