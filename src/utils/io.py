from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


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
        temp_path.replace(path)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def save_csv_from_dict(payload: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    pd.DataFrame([payload]).to_csv(path, index=False)
