from __future__ import annotations

import re
from pathlib import Path


EMO_LINE_RE = re.compile(
    r"^\[(?P<start>[\d\.]+)\s*-\s*(?P<end>[\d\.]+)\]\s+"
    r"(?P<utt>\S+)\s+"
    r"(?P<label>[a-z]{3})\s+"
    r"\[(?P<valence>-?[\d\.]+),\s*(?P<arousal>-?[\d\.]+),\s*(?P<dominance>-?[\d\.]+)\]"
)
TRANSCRIPT_LINE_RE = re.compile(
    r"^(?P<utt>\S+)\s+\[(?P<start>[\d\.]+)\s*-\s*(?P<end>[\d\.]+)\]:\s*(?P<text>.*)$"
)


def _session_from_utterance_id(utterance_id: str) -> int:
    return int(utterance_id[3:5])


def _speaker_from_utterance_id(utterance_id: str) -> str:
    return utterance_id.split("_")[-1][0]


def _dialogue_from_utterance_id(utterance_id: str) -> str:
    return "_".join(utterance_id.split("_")[:-1])


def _utterance_type(utterance_id: str) -> str:
    return "improvised" if "impro" in utterance_id else "scripted"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _candidate_iemocap_roots(configured_root: str | Path, project_root: Path | None = None) -> list[Path]:
    project_root = project_root or _project_root()
    workspace_root = project_root.parent
    configured_root = Path(configured_root).expanduser()
    candidates = [configured_root]
    if not configured_root.is_absolute():
        candidates.extend([project_root / configured_root, workspace_root / configured_root, workspace_root / configured_root.name])
    candidates.extend(
        [
            project_root / "IEMOCAP_full_release",
            project_root / "IEMOCAP",
            workspace_root / "IEMOCAP_full_release",
            workspace_root / "IEMOCAP",
            workspace_root / "data" / "IEMOCAP_full_release",
            workspace_root / "data" / "IEMOCAP",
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


def _looks_like_iemocap_root(path: Path) -> bool:
    return path.is_dir() and any(child.is_dir() for child in path.glob("Session*"))


def _resolve_iemocap_text_root(configured_root: str | Path, project_root: Path | None = None) -> Path:
    candidates = _candidate_iemocap_roots(configured_root, project_root=project_root)
    existing_but_invalid: list[Path] = []
    for candidate in candidates:
        if _looks_like_iemocap_root(candidate):
            return candidate.resolve()
        if candidate.exists():
            existing_but_invalid.append(candidate.resolve())
    checked_locations = ", ".join(str(path.resolve(strict=False)) for path in candidates)
    detail = f" Checked: {checked_locations}."
    if existing_but_invalid:
        detail += " Existing paths without Session folders: " + ", ".join(str(path) for path in existing_but_invalid)
    raise FileNotFoundError(f"IEMOCAP text root does not exist or does not contain Session folders: {configured_root}.{detail}")


def _load_transcriptions(session_dir: Path) -> dict[str, dict]:
    transcript_dir = session_dir / "dialog" / "transcriptions"
    transcripts: dict[str, dict] = {}
    if not transcript_dir.exists():
        return transcripts
    for transcript_file in sorted(transcript_dir.glob("*.txt")):
        with transcript_file.open("r", encoding="utf-8", errors="ignore") as handle:
            for raw_line in handle:
                match = TRANSCRIPT_LINE_RE.match(raw_line.strip())
                if match is None:
                    continue
                utterance_id = match.group("utt")
                transcripts[utterance_id] = {
                    "text": match.group("text").strip(),
                    "transcription_start": float(match.group("start")),
                    "transcription_end": float(match.group("end")),
                    "transcription_file": str(transcript_file.resolve()),
                }
    return transcripts


def build_iemocap_text_manifest(dataset_config: dict) -> list[dict]:
    dataset_root = _resolve_iemocap_text_root(dataset_config["root"])
    label_mapping = dataset_config["label_mapping"]
    classes = list(dataset_config["classes"])
    class_to_id = {name: index for index, name in enumerate(classes)}
    include_improvised = bool(dataset_config.get("include_improvised", True))
    include_scripted = bool(dataset_config.get("include_scripted", True))
    drop_empty_text = bool(dataset_config.get("drop_empty_text", True))
    manifest: list[dict] = []
    for session_dir in sorted(dataset_root.glob("Session*")):
        transcripts = _load_transcriptions(session_dir)
        emo_dir = session_dir / "dialog" / "EmoEvaluation"
        if not emo_dir.exists():
            continue
        for eval_file in sorted(emo_dir.glob("*.txt")):
            with eval_file.open("r", encoding="utf-8", errors="ignore") as handle:
                for raw_line in handle:
                    match = EMO_LINE_RE.match(raw_line.strip())
                    if match is None:
                        continue
                    utterance_id = match.group("utt")
                    raw_label = match.group("label")
                    target_label = label_mapping.get(raw_label)
                    if target_label is None or target_label not in class_to_id:
                        continue
                    utterance_kind = _utterance_type(utterance_id)
                    if utterance_kind == "improvised" and not include_improvised:
                        continue
                    if utterance_kind == "scripted" and not include_scripted:
                        continue
                    transcript = transcripts.get(utterance_id, {})
                    text = str(transcript.get("text", "")).strip()
                    if drop_empty_text and not text:
                        continue
                    manifest.append(
                        {
                            "utterance_id": utterance_id,
                            "text": text,
                            "raw_label": raw_label,
                            "label_name": target_label,
                            "label_id": class_to_id[target_label],
                            "session": _session_from_utterance_id(utterance_id),
                            "speaker": _speaker_from_utterance_id(utterance_id),
                            "dialogue_id": _dialogue_from_utterance_id(utterance_id),
                            "utterance_type": utterance_kind,
                            "start_time": float(match.group("start")),
                            "end_time": float(match.group("end")),
                            "duration": float(match.group("end")) - float(match.group("start")),
                            "valence": float(match.group("valence")),
                            "arousal": float(match.group("arousal")),
                            "dominance": float(match.group("dominance")),
                            "evaluation_file": str(eval_file.resolve()),
                            **transcript,
                        }
                    )
    if not manifest:
        raise RuntimeError("No usable IEMOCAP text utterances were found. Check dataset.root and label mapping.")
    return manifest
