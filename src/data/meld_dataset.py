from __future__ import annotations

import json
import re
from pathlib import Path
import subprocess
import warnings

import pandas as pd

try:
    import torchaudio
except Exception:
    torchaudio = None


REQUIRED_FILES = {
    "train": "train_sent_emo.csv",
    "dev": "dev_sent_emo.csv",
    "test": "test_sent_emo.csv",
}

SUPPORTED_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".mp4"}
VIDEO_AUDIO_SUFFIXES = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _candidate_meld_roots(configured_root: str | Path, project_root: Path | None = None) -> list[Path]:
    project_root = project_root or _project_root()
    configured_root = Path(configured_root).expanduser()
    candidates = [configured_root]
    if not configured_root.is_absolute():
        candidates.extend(
            [
                project_root / configured_root,
                project_root / configured_root.name,
                project_root.parent / configured_root,
                project_root.parent / configured_root.name,
            ]
        )
    candidates.extend(
        [
            project_root / "MELD.Raw",
            project_root / "MELD",
            project_root / "data" / "MELD",
            project_root.parent / "MELD.Raw",
            project_root.parent / "MELD",
            project_root.parent / "data" / "MELD",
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
        detail += " Existing paths without all MELD sent_emo CSV files: " + ", ".join(
            str(path) for path in existing_but_invalid
        )
    raise FileNotFoundError(f"MELD root does not contain train/dev/test sent_emo CSV files: {configured_root}.{detail}")


def _candidate_audio_roots(dataset_config: dict, dataset_root: Path) -> list[Path]:
    configured_audio_root = dataset_config.get("audio_root")
    roots = []
    if configured_audio_root:
        audio_root = Path(configured_audio_root).expanduser()
        roots.append(audio_root if audio_root.is_absolute() else dataset_root / audio_root)
    roots.append(dataset_root)

    unique_roots: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root.resolve(strict=False))
        if key in seen:
            continue
        seen.add(key)
        unique_roots.append(root)
    return unique_roots


def _iter_audio_files(root: Path):
    if not root.exists():
        return
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES:
            yield path


def _split_aliases(split_name: str) -> set[str]:
    if split_name == "train":
        return {"train", "train_splits"}
    if split_name == "dev":
        return {"dev", "valid", "validation", "dev_splits_complete"}
    if split_name == "test":
        return {"test", "test_splits", "output_repeated_splits_test"}
    return {split_name}


def _log_info(logger, message: str, *args) -> None:
    if logger is not None:
        logger.info(message, *args)


def _build_audio_index(
    audio_roots: list[Path],
    logger=None,
    progress_interval: int = 1000,
) -> tuple[dict[tuple[str, str], Path], dict[str, Path]]:
    by_split: dict[tuple[str, str], Path] = {}
    by_stem: dict[str, Path] = {}
    total_files = 0
    _log_info(logger, "Indexing MELD media files under: %s", ", ".join(str(root) for root in audio_roots))
    for root in audio_roots:
        root_files = 0
        for path in _iter_audio_files(root):
            total_files += 1
            root_files += 1
            stem = path.stem
            by_stem.setdefault(stem, path.resolve())
            path_parts = {part.lower() for part in path.parts}
            for split_name in REQUIRED_FILES:
                if path_parts & _split_aliases(split_name):
                    by_split.setdefault((split_name, stem), path.resolve())
            if progress_interval > 0 and total_files % progress_interval == 0:
                _log_info(logger, "Indexed %d MELD media files so far...", total_files)
        _log_info(logger, "Indexed %d MELD media files from %s", root_files, root)
    _log_info(
        logger,
        "Finished MELD media index: %d files, %d split-aware entries, %d stem entries.",
        total_files,
        len(by_split),
        len(by_stem),
    )
    return by_split, by_stem


def _resolve_audio_path(split_name: str, clip_stem: str, audio_index: tuple[dict[tuple[str, str], Path], dict[str, Path]]) -> Path | None:
    by_split, by_stem = audio_index
    return by_split.get((split_name, clip_stem)) or by_stem.get(clip_stem)


def _media_validation_cache_path(dataset_config: dict, dataset_root: Path) -> Path | None:
    configured_path = dataset_config.get("media_validation_cache")
    if configured_path is False:
        return None
    if configured_path:
        path = Path(configured_path).expanduser()
        return path if path.is_absolute() else dataset_root / path
    return dataset_root / ".ser_media_validation_cache.json"


def _load_media_validation_cache(cache_path: Path | None) -> dict:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        with cache_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _save_media_validation_cache(cache: dict, cache_path: Path | None) -> None:
    if cache_path is None:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2, sort_keys=True)
    except OSError:
        return


def _media_signature(path: Path) -> dict:
    stat = path.stat()
    return {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _decode_probe_video_audio(path: Path, timeout_seconds: float) -> tuple[bool, str | None]:
    try:
        import imageio_ffmpeg
    except Exception as exc:
        return False, f"imageio-ffmpeg is not installed: {exc}"

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-t",
        "0.1",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return False, f"ffmpeg probe timed out after {timeout_seconds:.1f}s"
    except OSError as exc:
        return False, str(exc)

    if completed.returncode == 0:
        return True, None
    error = completed.stderr.decode("utf-8", errors="replace").strip()
    return False, error or f"ffmpeg exited with status {completed.returncode}"


def _is_media_decodable(
    path: Path,
    cache: dict,
    timeout_seconds: float,
) -> tuple[bool, str | None, bool]:
    if path.suffix.lower() not in VIDEO_AUDIO_SUFFIXES:
        return True, None, False

    signature = _media_signature(path)
    cache_key = str(path.resolve())
    cached = cache.get(cache_key)
    if (
        isinstance(cached, dict)
        and cached.get("size") == signature["size"]
        and cached.get("mtime_ns") == signature["mtime_ns"]
        and "ok" in cached
    ):
        return bool(cached["ok"]), cached.get("error"), False

    ok, error = _decode_probe_video_audio(path, timeout_seconds=timeout_seconds)
    cache[cache_key] = {**signature, "ok": ok, "error": error}
    return ok, error, True


def _column(row, name: str, default=None):
    return row[name] if name in row and not pd.isna(row[name]) else default


_FFMPEG_DURATION_PATTERN = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def _probe_duration_with_ffmpeg(path: Path, timeout_seconds: float = 8.0) -> float:
    """Read the container duration from ffmpeg's header output without decoding the stream."""
    try:
        import imageio_ffmpeg
    except Exception:
        return 0.0

    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path)]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_seconds,
        )
    except (subprocess.TimeoutExpired, OSError):
        return 0.0

    # ffmpeg exits non-zero here because no output file is given; the header is still printed.
    match = _FFMPEG_DURATION_PATTERN.search(completed.stderr.decode("utf-8", errors="replace"))
    if match is None:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)


def _cached_media_duration(path: Path, cache: dict | None, timeout_seconds: float) -> tuple[float, bool]:
    """Return (duration, cache_changed) for video-backed media, reusing the media validation cache."""
    signature = _media_signature(path)
    cache_key = str(path.resolve())
    cached = cache.get(cache_key) if cache is not None else None
    if (
        isinstance(cached, dict)
        and cached.get("size") == signature["size"]
        and cached.get("mtime_ns") == signature["mtime_ns"]
        and float(cached.get("duration", 0.0) or 0.0) > 0
    ):
        return float(cached["duration"]), False

    duration = _probe_duration_with_ffmpeg(path, timeout_seconds=timeout_seconds)
    if cache is None or duration <= 0:
        return duration, False
    entry = cached if isinstance(cached, dict) and cached.get("size") == signature["size"] and cached.get("mtime_ns") == signature["mtime_ns"] else dict(signature)
    entry["duration"] = duration
    cache[cache_key] = entry
    return duration, True


def _audio_duration_seconds(audio_path: Path, cache: dict | None = None, timeout_seconds: float = 8.0) -> tuple[float, bool]:
    """Return (duration_seconds, cache_changed). Duration is 0.0 only if every backend fails."""
    audio_path = Path(audio_path)
    if audio_path.suffix.lower() in VIDEO_AUDIO_SUFFIXES:
        # torchaudio/soundfile usually cannot read .mp4 containers; ask ffmpeg instead.
        duration, changed = _cached_media_duration(audio_path, cache, timeout_seconds)
        if duration > 0:
            return duration, changed

    return _audio_file_duration_seconds(audio_path), False


def _audio_file_duration_seconds(audio_path: Path) -> float:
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
    return 0.0


def has_meld_media(dataset_config: dict) -> bool:
    dataset_root, _ = _resolve_meld_root(dataset_config["root"])
    return any(any(_iter_audio_files(root)) for root in _candidate_audio_roots(dataset_config, dataset_root))


def build_meld_manifest(dataset_config: dict, logger=None) -> list[dict]:
    dataset_root, csvs = _resolve_meld_root(dataset_config["root"])
    audio_roots = _candidate_audio_roots(dataset_config, dataset_root)
    progress_interval = int(dataset_config.get("manifest_log_interval", 1000))
    cache_save_interval = int(dataset_config.get("media_validation_cache_save_interval", 250))
    _log_info(logger, "Resolved MELD root to %s", dataset_root)
    audio_index = _build_audio_index(audio_roots, logger=logger, progress_interval=progress_interval)
    label_mapping = {str(key).strip().lower(): value for key, value in dataset_config["label_mapping"].items()}
    classes = list(dataset_config["classes"])
    class_to_id = {name: index for index, name in enumerate(classes)}
    require_audio = bool(dataset_config.get("require_audio", True))
    validate_media = bool(dataset_config.get("validate_media", False))
    media_validation_timeout = float(dataset_config.get("media_validation_timeout_seconds", 8.0))
    media_validation_cache_path = _media_validation_cache_path(dataset_config, dataset_root)
    # The cache also stores clip durations, so load it even when media validation is off.
    media_validation_cache = _load_media_validation_cache(media_validation_cache_path)
    media_validation_cache_changed = False
    if validate_media:
        _log_info(
            logger,
            "MELD media validation enabled: cache=%s entries=%d timeout=%.1fs",
            media_validation_cache_path,
            len(media_validation_cache),
            media_validation_timeout,
        )

    split_frames = {split_name: pd.read_csv(csv_path) for split_name, csv_path in csvs.items()}
    split_counts = {split_name: len(frame) for split_name, frame in split_frames.items()}
    total_rows = sum(split_counts.values())
    _log_info(
        logger,
        "Reading MELD split CSVs: %s (%d rows total).",
        ", ".join(f"{split_name}={count}" for split_name, count in split_counts.items()),
        total_rows,
    )

    manifest: list[dict] = []
    processed_rows = 0
    new_media_probes = 0
    skipped_missing_audio = 0
    skipped_invalid_audio = 0
    unknown_duration = 0
    for split_name, frame in split_frames.items():
        csv_path = csvs[split_name]
        for row_index, row in frame.iterrows():
            processed_rows += 1
            raw_label = str(_column(row, "Emotion", "")).strip().lower()
            target_label = label_mapping.get(raw_label)
            try:
                if target_label is None or target_label not in class_to_id:
                    continue

                dialogue_id = _column(row, "Dialogue_ID", "")
                utterance_index = _column(row, "Utterance_ID", row_index)
                clip_stem = f"dia{dialogue_id}_utt{utterance_index}"
                audio_path = _resolve_audio_path(split_name, clip_stem, audio_index)
                if audio_path is None:
                    skipped_missing_audio += 1
                    if require_audio:
                        continue
                elif validate_media:
                    ok, error, changed = _is_media_decodable(
                        audio_path,
                        cache=media_validation_cache,
                        timeout_seconds=media_validation_timeout,
                    )
                    media_validation_cache_changed = media_validation_cache_changed or changed
                    if changed:
                        new_media_probes += 1
                        if cache_save_interval > 0 and new_media_probes % cache_save_interval == 0:
                            _save_media_validation_cache(media_validation_cache, media_validation_cache_path)
                            _log_info(
                                logger,
                                "MELD media validation progress: probed %d new files, rows %d/%d, usable=%d, invalid=%d.",
                                new_media_probes,
                                processed_rows,
                                total_rows,
                                len(manifest),
                                skipped_invalid_audio,
                            )
                    if not ok:
                        skipped_invalid_audio += 1
                        if require_audio:
                            continue

                duration = 0.0
                if audio_path is not None:
                    duration, changed = _audio_duration_seconds(
                        audio_path,
                        cache=media_validation_cache,
                        timeout_seconds=media_validation_timeout,
                    )
                    media_validation_cache_changed = media_validation_cache_changed or changed
                    if duration <= 0:
                        unknown_duration += 1

                manifest.append(
                    {
                        "audio_path": None if audio_path is None else str(audio_path),
                        "utterance_id": f"{split_name}_{clip_stem}",
                        "clip_id": clip_stem,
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
                        "duration": duration,
                        "source_csv": str(csv_path),
                    }
                )
            finally:
                if progress_interval > 0 and processed_rows % progress_interval == 0:
                    _log_info(
                        logger,
                        "MELD manifest progress: rows %d/%d, usable=%d, missing_audio=%d, invalid_media=%d, new_probes=%d.",
                        processed_rows,
                        total_rows,
                        len(manifest),
                        skipped_missing_audio,
                        skipped_invalid_audio,
                        new_media_probes,
                    )

    if not manifest:
        detail = ""
        if skipped_missing_audio:
            detail = f" Skipped {skipped_missing_audio} rows without matching MELD audio/video clips."
        if skipped_invalid_audio:
            detail += f" Skipped {skipped_invalid_audio} rows with undecodable MELD media."
        raise RuntimeError("No usable MELD speech utterances were found. Check dataset.root, audio_root, and label mapping." + detail)
    if media_validation_cache_changed:
        _save_media_validation_cache(media_validation_cache, media_validation_cache_path)
        _log_info(logger, "Saved MELD media validation cache to %s", media_validation_cache_path)
    if unknown_duration:
        warnings.warn(
            f"Could not determine the duration of {unknown_duration} MELD clips; "
            "they will be used whole (truncated to max_duration_seconds) instead of being split.",
            stacklevel=2,
        )
    if skipped_invalid_audio:
        warnings.warn(
            f"Skipped {skipped_invalid_audio} MELD rows with undecodable audio/video media.",
            stacklevel=2,
        )
    _log_info(
        logger,
        "Finished MELD manifest: usable=%d/%d rows, missing_audio=%d, invalid_media=%d, new_media_probes=%d, unknown_duration=%d.",
        len(manifest),
        total_rows,
        skipped_missing_audio,
        skipped_invalid_audio,
        new_media_probes,
        unknown_duration,
    )
    return manifest
