from __future__ import annotations

from src.data.iemocap_text_dataset import build_iemocap_text_manifest
from src.data.meld_dataset import build_meld_manifest


def _normalize_dataset_name(value: str | None) -> str:
    return str(value or "").strip().lower().replace("-", "").replace("_", "")


def build_dataset_manifest(dataset_config: dict) -> list[dict]:
    dataset_name = _normalize_dataset_name(dataset_config.get("loader") or dataset_config.get("name"))
    if dataset_name in {"iemocaptext", "iemocap"}:
        return build_iemocap_text_manifest(dataset_config)
    if dataset_name == "meld":
        return build_meld_manifest(dataset_config)
    raise ValueError("Unsupported dataset loader. Set dataset.loader or dataset.name to one of: iemocap_text, meld.")
