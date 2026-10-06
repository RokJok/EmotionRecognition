from __future__ import annotations

from pathlib import Path

try:
    import torchaudio
except Exception:
    torchaudio = None


DEFAULT_SPEAKER_METADATA = {
    "03": {"gender": "male", "age": 31},
    "08": {"gender": "female", "age": 34},
    "09": {"gender": "female", "age": 21},
    "10": {"gender": "male", "age": 32},
    "11": {"gender": "male", "age": 26},
    "12": {"gender": "male", "age": 30},
    "13": {"gender": "female", "age": 32},
    "14": {"gender": "female", "age": 35},
    "15": {"gender": "male", "age": 25},
    "16": {"gender": "female", "age": 31},
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _candidate_emodb_roots(configured_root: str | Path) -> list[Path]:
    project_root = _project_root()
    configured_root = Path(configured_root).expanduser()
    candidates = [configured_root]

    if not configured_root.is_absolute():
        candidates.append(project_root / configured_root)
        candidates.append(project_root / configured_root.name)

    candidates.extend(
        [
            project_root / "EMODB",
            project_root / "Emo-DB",
            project_root / "EMO-DB",
            project_root / "data" / "EMODB",
            project_root / "data" / "Emo-DB",
            project_root / "data" / "EMO-DB",
        ]
    )

    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve(strict=False))
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)
    return unique_candidates


def _iter_audio_files(root: Path):
    return (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")


def _looks_like_emodb_root(path: Path) -> bool:
    return path.is_dir() and any(_iter_audio_files(path))


def _resolve_emodb_root(configured_root: str | Path) -> Path:
    candidates = _candidate_emodb_roots(configured_root)
    existing_but_invalid: list[Path] = []

    for candidate in candidates:
        if _looks_like_emodb_root(candidate):
            return candidate.resolve()
        if candidate.exists():
            existing_but_invalid.append(candidate.resolve())

    checked_locations = ", ".join(str(path.resolve(strict=False)) for path in candidates)
    detail = f" Checked: {checked_locations}."
    if existing_but_invalid:
        invalid_locations = ", ".join(str(path) for path in existing_but_invalid)
        detail += f" Existing paths without wav files: {invalid_locations}."
    raise FileNotFoundError(f"EMODB root does not exist or does not contain wav files: {configured_root}.{detail}")


def _audio_duration_seconds(audio_path: Path) -> float:
    if torchaudio is not None:
        try:
            metadata = torchaudio.info(str(audio_path))
            if metadata.sample_rate > 0:
                return float(metadata.num_frames) / float(metadata.sample_rate)
        except Exception:
            pass

    try:
        import soundfile as sf

        metadata = sf.info(str(audio_path))
        if metadata.samplerate > 0:
            return float(metadata.frames) / float(metadata.samplerate)
    except Exception:
        pass

    if torchaudio is not None:
        waveform, sample_rate = torchaudio.load(str(audio_path))
        return float(waveform.shape[-1]) / float(sample_rate)
    return 0.0


def build_emodb_manifest(dataset_config: dict) -> list[dict]:
    dataset_root = _resolve_emodb_root(dataset_config["root"])
    label_mapping = {str(key).upper(): value for key, value in dataset_config["label_mapping"].items()}
    classes = list(dataset_config["classes"])
    class_to_id = {name: index for index, name in enumerate(classes)}
    speaker_metadata = dataset_config.get("speaker_metadata", DEFAULT_SPEAKER_METADATA)

    manifest: list[dict] = []
    for audio_path in sorted(_iter_audio_files(dataset_root)):
        utterance_id = audio_path.stem
        if len(utterance_id) < 6:
            continue

        speaker_id = utterance_id[:2]
        text_code = utterance_id[2:5]
        raw_label = utterance_id[5].upper()
        target_label = label_mapping.get(raw_label)
        if target_label is None or target_label not in class_to_id:
            continue

        speaker_info = speaker_metadata.get(speaker_id, {})
        manifest.append(
            {
                "audio_path": str(audio_path.resolve()),
                "utterance_id": utterance_id,
                "raw_label": raw_label,
                "label_name": target_label,
                "label_id": class_to_id[target_label],
                "speaker": speaker_id,
                "text_code": text_code,
                "variant": utterance_id[6:] or None,
                "duration": _audio_duration_seconds(audio_path),
                "speaker_gender": speaker_info.get("gender"),
                "speaker_age": speaker_info.get("age"),
            }
        )

    if not manifest:
        raise RuntimeError("No usable EMODB utterances were found. Check dataset.root and label mapping.")
    return manifest
