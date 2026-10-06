from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import yaml

from src.utils.io import ensure_dir


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() == ".json":
            return json.load(handle)
        return yaml.safe_load(handle)


def save_config(config: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def default_dataset_registry_path() -> Path:
    return project_root() / "configs" / "datasets.yaml"


def load_dataset_registry(path: str | Path | None = None) -> dict:
    registry_path = Path(path) if path is not None else default_dataset_registry_path()
    payload = load_config(registry_path)
    datasets = payload.get("datasets", payload)
    if not isinstance(datasets, dict):
        raise ValueError(f"Dataset registry at {registry_path} must contain a top-level 'datasets' mapping.")
    return datasets


def get_dataset_profile(dataset_name: str, registry_path: str | Path | None = None) -> dict:
    registry = load_dataset_registry(registry_path)
    try:
        profile = deepcopy(registry[dataset_name])
    except KeyError as exc:
        available = ", ".join(sorted(registry))
        raise KeyError(f"Unknown dataset '{dataset_name}'. Available datasets: {available}") from exc
    profile.setdefault("name", dataset_name)
    return profile


def hydrate_dataset_config(config: dict, registry_path: str | Path | None = None) -> dict:
    resolved = deepcopy(config)
    dataset_config = resolved.get("dataset") or {}
    dataset_name = dataset_config.get("name")
    if not dataset_name:
        return resolved

    profile = get_dataset_profile(str(dataset_name), registry_path=registry_path)
    split_defaults = deepcopy(profile.pop("split", {}))
    profile.setdefault("name", str(dataset_name))

    dataset_section = resolved.setdefault("dataset", {})
    for key, value in profile.items():
        dataset_section.setdefault(key, deepcopy(value))

    split_section = resolved.setdefault("split", {})
    for key, value in split_defaults.items():
        split_section.setdefault(key, deepcopy(value))

    return resolved


def apply_dataset_profile(config: dict, dataset_name: str, registry_path: str | Path | None = None) -> dict:
    resolved = deepcopy(config)
    profile = get_dataset_profile(str(dataset_name), registry_path=registry_path)
    split_defaults = deepcopy(profile.pop("split", {}))
    resolved["dataset"] = {"name": str(dataset_name), **profile}
    resolved["split"] = split_defaults
    return resolved


def make_output_dir(config: dict) -> Path:
    output_root = Path(config["experiment"].get("output_root", "outputs"))
    run_name = config["experiment"].get("run_name") or config["model"]["name"]
    return output_root / run_name


def resolve_output_dir(config: dict, allow_existing: bool = False) -> Path:
    experiment_config = config.setdefault("experiment", {})
    base_run_name = experiment_config.get("run_name") or config["model"]["name"]
    experiment_config["run_name"] = base_run_name

    output_dir = make_output_dir(config)
    if allow_existing or not output_dir.exists():
        return output_dir

    suffix = 2
    while True:
        candidate_run_name = f"{base_run_name}_{suffix}"
        candidate_dir = Path(experiment_config.get("output_root", "outputs")) / candidate_run_name
        if not candidate_dir.exists():
            experiment_config["run_name"] = candidate_run_name
            return candidate_dir
        suffix += 1
