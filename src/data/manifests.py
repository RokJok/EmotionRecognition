from __future__ import annotations

from src.data.emodb_dataset import build_emodb_manifest
from src.data.iemocap_dataset import build_iemocap_manifest
from src.data.meld_dataset import build_meld_manifest


def _normalize_dataset_name(value: str | None) -> str:
    return str(value or "").strip().lower().replace("-", "").replace("_", "")


def build_dataset_manifest(dataset_config: dict, logger=None) -> list[dict]:
    dataset_name = _normalize_dataset_name(dataset_config.get("loader") or dataset_config.get("name"))

    if dataset_name == "iemocap":
        return build_iemocap_manifest(dataset_config)
    if dataset_name == "emodb":
        return build_emodb_manifest(dataset_config)
    if dataset_name == "meld":
        return build_meld_manifest(dataset_config, logger=logger)

    raise ValueError(
        "Unsupported dataset loader. Set dataset.loader or dataset.name to one of: iemocap, emodb, meld."
    )
