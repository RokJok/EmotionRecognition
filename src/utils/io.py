from __future__ import annotations

import errno
import json
import os
import tempfile
import time
from pathlib import Path

import pandas as pd


ATOMIC_REPLACE_ATTEMPTS = 12
ATOMIC_REPLACE_INITIAL_DELAY_SECONDS = 0.025
ATOMIC_REPLACE_MAX_DELAY_SECONDS = 0.5
WINDOWS_RETRYABLE_REPLACE_ERRORS = {5, 32}


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _replace_with_retry(source: Path, destination: Path) -> None:
    delay = ATOMIC_REPLACE_INITIAL_DELAY_SECONDS
    for attempt in range(ATOMIC_REPLACE_ATTEMPTS):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            retryable = (
                isinstance(exc, PermissionError)
                or exc.errno in {errno.EACCES, errno.EPERM}
                or getattr(exc, "winerror", None) in WINDOWS_RETRYABLE_REPLACE_ERRORS
            )
            if not retryable or attempt == ATOMIC_REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, ATOMIC_REPLACE_MAX_DELAY_SECONDS)


def save_json(payload: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            delete=False,
            dir=path.parent,
            prefix=f"{path.name}.tmp-",
            suffix=".json",
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temp_path, path)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def save_csv_from_dict(payload: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    pd.DataFrame([payload]).to_csv(path, index=False)
