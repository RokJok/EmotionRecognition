from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from src.data.iemocap_text_dataset import _resolve_iemocap_text_root
from src.data.meld_dataset import _resolve_meld_root
from src.utils.config import apply_dataset_profile, hydrate_dataset_config, load_config, load_dataset_registry, save_config
from src.utils.io import ensure_dir


def normalize_dataset_name(value: str | None) -> str:
    return str(value or "").strip().lower().replace("-", "").replace("_", "")


def set_nested_value(config: dict, dotted_key: str, value) -> None:
    keys = dotted_key.split(".")
    cursor = config
    for key in keys[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[keys[-1]] = value


def apply_overrides(config: dict, overrides: dict | None) -> None:
    for dotted_key, value in (overrides or {}).items():
        set_nested_value(config, dotted_key, value)


def load_base_config(base_dir: Path, config_path: str | Path) -> dict:
    path = Path(config_path)
    if not path.is_absolute():
        path = base_dir / path
    return load_config(path)


def sanitize_name_part(value) -> str:
    text = str(value).strip().replace("\\", "_").replace("/", "_").replace(".", "p")
    safe_chars = [char if char.isalnum() or char in {"-", "_"} else "_" for char in text]
    return "_".join(part for part in "".join(safe_chars).split("_") if part)


def grid_combinations(grid: dict | None) -> list[tuple[dict, str]]:
    if not grid:
        return [({}, "")]
    keys = list(grid.keys())
    values = [grid[key] if isinstance(grid[key], list) else [grid[key]] for key in keys]
    combinations = []
    for combo in itertools.product(*values):
        overrides = dict(zip(keys, combo))
        suffix_parts = [f"{sanitize_name_part(key.split('.')[-1])}_{sanitize_name_part(value)}" for key, value, options in zip(keys, combo, values) if len(options) > 1]
        combinations.append((overrides, "_".join(suffix_parts)))
    return combinations


def model_entries(models_config) -> list[dict]:
    if isinstance(models_config, dict):
        entries = []
        for name, payload in models_config.items():
            if isinstance(payload, str):
                entries.append({"name": name, "base_config": payload})
            else:
                entry = dict(payload)
                entry.setdefault("name", name)
                entries.append(entry)
        return entries
    return [{"base_config": payload} if isinstance(payload, str) else dict(payload) for payload in models_config]


def resolve_test_groups(dataset_name: str, group_spec, registry: dict) -> list:
    if isinstance(group_spec, dict):
        group_spec = group_spec.get(dataset_name, group_spec.get("default", "all"))
    if group_spec is None or group_spec == "all":
        selectable_groups = registry[dataset_name].get("split", {}).get("selectable_groups")
        if not selectable_groups:
            raise ValueError(f"Dataset '{dataset_name}' has no split.selectable_groups in the dataset registry.")
        return list(selectable_groups)
    if isinstance(group_spec, list):
        return list(group_spec)
    return [group_spec]


def prepare_dataset_config(base_config: dict, dataset_name: str, test_group, seed, run_name: str, candidate_name: str, overrides: dict | None = None) -> dict:
    config = apply_dataset_profile(base_config, dataset_name)
    apply_overrides(config, overrides)
    set_nested_value(config, "split.test_group", test_group)
    set_nested_value(config, "experiment.seed", seed)
    set_nested_value(config, "experiment.run_name", run_name)
    set_nested_value(config, "experiment.candidate_name", candidate_name)
    return config


def write_generated_config(config: dict, generated_dir: Path, run_name: str) -> Path:
    out_path = generated_dir / f"{run_name}.yaml"
    save_config(config, out_path)
    return out_path


def expand_matrix_config(matrix_config: dict, base_dir: Path, generated_dir: Path, registry: dict) -> list[Path]:
    if matrix_config.get("enabled", True) is False:
        return []
    generated_paths: list[Path] = []
    candidate_include_seed = bool(matrix_config.get("candidate_include_seed", True))
    for dataset_name in list(matrix_config["datasets"]):
        dataset_name = str(dataset_name)
        test_groups = resolve_test_groups(dataset_name, matrix_config.get("test_groups", "all"), registry)
        split_defaults = registry[dataset_name].get("split", {})
        group_label = sanitize_name_part(split_defaults.get("group_label", split_defaults.get("group_by", "group")))
        for model_entry in model_entries(matrix_config["models"]):
            base_config = load_base_config(base_dir, model_entry["base_config"])
            model_name = model_entry.get("name") or base_config.get("model", {}).get("name")
            merged_overrides = {**matrix_config.get("overrides", {}), **matrix_config.get("dataset_overrides", {}).get(dataset_name, {}), **model_entry.get("overrides", {})}
            for seed in list(matrix_config.get("seeds", [42])):
                candidate_parts = [matrix_config.get("name_prefix", "baseline"), dataset_name, model_name]
                if candidate_include_seed:
                    candidate_parts.extend(["seed", seed])
                candidate_name = "_".join(sanitize_name_part(part) for part in candidate_parts)
                for test_group in test_groups:
                    run_parts = [candidate_name]
                    if not candidate_include_seed:
                        run_parts.extend(["seed", seed])
                    run_parts.extend(["test", group_label, test_group])
                    run_name = "_".join(sanitize_name_part(part) for part in run_parts)
                    generated_paths.append(write_generated_config(prepare_dataset_config(base_config, dataset_name, test_group, seed, run_name, candidate_name, merged_overrides), generated_dir, run_name))
    return generated_paths


def expand_top_model_sweeps(sweeps_config, base_dir: Path, generated_dir: Path, registry: dict) -> list[Path]:
    generated_paths: list[Path] = []
    for sweep_config in sweeps_config or []:
        if sweep_config.get("enabled", True) is False:
            continue
        dataset_name = str(sweep_config["dataset"])
        base_config = load_base_config(base_dir, sweep_config["base_config"])
        model_name = sweep_config.get("model") or base_config.get("model", {}).get("name")
        test_groups = resolve_test_groups(dataset_name, sweep_config.get("test_groups", "all"), registry)
        split_defaults = registry[dataset_name].get("split", {})
        group_label = sanitize_name_part(split_defaults.get("group_label", split_defaults.get("group_by", "group")))
        candidate_include_seed = bool(sweep_config.get("candidate_include_seed", True))
        if "trials" in sweep_config:
            trial_combinations = [
                (dict(trial.get("overrides", {})), sanitize_name_part(trial["name"]))
                for trial in sweep_config.get("trials", [])
                if trial.get("enabled", True) is not False
            ]
        else:
            trial_combinations = grid_combinations(sweep_config.get("grid", {}))
        for grid_overrides, suffix in trial_combinations:
            merged_overrides = {**sweep_config.get("overrides", {}), **grid_overrides}
            for seed in list(sweep_config.get("seeds", [42])):
                candidate_parts = [sweep_config.get("name_prefix", f"tune_{dataset_name}_{model_name}"), dataset_name, model_name]
                if candidate_include_seed:
                    candidate_parts.extend(["seed", seed])
                if suffix:
                    candidate_parts.append(suffix)
                candidate_name = "_".join(sanitize_name_part(part) for part in candidate_parts)
                for test_group in test_groups:
                    run_parts = [candidate_name]
                    if not candidate_include_seed:
                        run_parts.extend(["seed", seed])
                    run_parts.extend(["test", group_label, test_group])
                    run_name = "_".join(sanitize_name_part(part) for part in run_parts)
                    generated_paths.append(write_generated_config(prepare_dataset_config(base_config, dataset_name, test_group, seed, run_name, candidate_name, merged_overrides), generated_dir, run_name))
    return generated_paths


def resolve_config_with_overrides(base_config: dict, overrides: dict | None) -> dict:
    overrides = overrides or {}
    dataset_name = overrides.get("dataset.name")
    if dataset_name is not None:
        config = apply_dataset_profile(base_config, str(dataset_name))
        overrides = {key: value for key, value in overrides.items() if key != "dataset.name"}
    else:
        config = hydrate_dataset_config(base_config)
    apply_overrides(config, overrides)
    return config


def expand_batch_config(batch_config: dict, base_dir: Path) -> list[Path]:
    generated_dir = base_dir / "_generated"
    ensure_dir(generated_dir)
    generated_paths: list[Path] = []
    registry = load_dataset_registry()
    for experiment in batch_config.get("experiments", []):
        if experiment.get("enabled", True) is False:
            continue
        base_config = resolve_config_with_overrides(load_base_config(base_dir, experiment["base_config"]), experiment.get("overrides", {}))
        set_nested_value(base_config, "experiment.run_name", experiment["name"])
        set_nested_value(base_config, "experiment.candidate_name", experiment.get("candidate_name", experiment["name"]))
        generated_paths.append(write_generated_config(base_config, generated_dir, experiment["name"]))
    if batch_config.get("matrix"):
        generated_paths.extend(expand_matrix_config(batch_config["matrix"], base_dir, generated_dir, registry))
    for matrix in batch_config.get("matrices", []):
        generated_paths.extend(expand_matrix_config(matrix, base_dir, generated_dir, registry))
    generated_paths.extend(expand_top_model_sweeps(batch_config.get("top_model_sweeps", []), base_dir, generated_dir, registry))
    return generated_paths


def validate_dataset_available(config: dict) -> tuple[bool, str | None]:
    dataset_config = config.get("dataset", {})
    dataset_name = normalize_dataset_name(dataset_config.get("loader") or dataset_config.get("name"))
    try:
        if dataset_name in {"iemocaptext", "iemocap"}:
            _resolve_iemocap_text_root(dataset_config.get("root"))
            return True, None
        if dataset_name == "meld":
            _resolve_meld_root(dataset_config.get("root"))
            return True, None
    except FileNotFoundError as exc:
        return False, str(exc)
    return True, None


def filter_missing_dataset_configs(config_paths: list[Path]) -> list[Path]:
    available_paths = []
    for config_path in config_paths:
        config = hydrate_dataset_config(load_config(config_path))
        available, error = validate_dataset_available(config)
        if available:
            available_paths.append(config_path)
        else:
            print(f"Skipping {config_path}: {error}")
    return available_paths


def completed_output_dirs_for_config(config_path: Path) -> list[Path]:
    config = load_config(config_path)
    experiment_config = config.get("experiment", {})
    model_config = config.get("model", {})
    run_name = experiment_config.get("run_name") or model_config.get("name")
    if not run_name:
        return []

    output_root = Path(experiment_config.get("output_root", "outputs"))
    if not output_root.exists():
        return []

    candidates = [
        path for path in output_root.glob(f"{run_name}*")
        if path.is_dir() and (path.name == run_name or path.name.startswith(f"{run_name}_"))
    ]
    return [
        path for path in candidates
        if (path / "evaluation" / "val" / "metrics.json").exists()
        and (path / "evaluation" / "test" / "metrics.json").exists()
    ]


def filter_completed_configs(config_paths: list[Path]) -> list[Path]:
    pending_paths: list[Path] = []
    skipped = 0
    for config_path in config_paths:
        if completed_output_dirs_for_config(config_path):
            skipped += 1
            continue
        pending_paths.append(config_path)
    if skipped:
        print(f"Skipped {skipped} completed config(s).")
    return pending_paths


def slice_from_start_at(config_paths: list[Path], start_at: int | None) -> list[Path]:
    if start_at is None:
        return config_paths
    if start_at < 1:
        raise ValueError("--start_at is 1-based and must be at least 1.")
    if start_at > len(config_paths):
        raise ValueError(f"--start_at {start_at} is beyond the prepared config count ({len(config_paths)}).")
    skipped = start_at - 1
    if skipped:
        print(f"Starting at config #{start_at}; skipped the first {skipped} prepared config(s).")
    return config_paths[skipped:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multiple text emotion experiments sequentially.")
    parser.add_argument("--config_dir", type=str, default=None)
    parser.add_argument("--batch_config", type=str, default=None)
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--start_at", type=int, default=None)
    parser.add_argument("--skip_missing_datasets", action="store_true")
    parser.add_argument("--skip_completed", action="store_true")
    args = parser.parse_args()
    config_paths: list[Path] = []
    if args.config_dir:
        config_paths.extend(sorted(path for path in Path(args.config_dir).glob("*.yaml") if not path.name.startswith("batch") and "_generated" not in path.parts))
    if args.batch_config:
        batch_path = Path(args.batch_config)
        config_paths.extend(expand_batch_config(load_config(batch_path), batch_path.parent))
    if args.skip_missing_datasets:
        config_paths = filter_missing_dataset_configs(config_paths)
    total_prepared = len(config_paths)
    config_paths = slice_from_start_at(config_paths, args.start_at)
    if args.skip_completed:
        config_paths = filter_completed_configs(config_paths)
    if not config_paths:
        print("No experiment configs to run.")
        return
    print(f"Prepared {len(config_paths)} experiment config(s).")
    if len(config_paths) != total_prepared:
        print(f"Original prepared count before resume filters: {total_prepared}.")
    for config_path in config_paths:
        command = [args.python, "train.py", "--config", str(config_path)]
        print(f"Running: {' '.join(command)}")
        if not args.dry_run:
            subprocess.run(command, check=True)
    if not args.dry_run:
        subprocess.run([args.python, "summarize_results.py", "--results_dir", "outputs"], check=True)


if __name__ == "__main__":
    main()
