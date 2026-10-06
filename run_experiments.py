from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from src.data.emodb_dataset import _resolve_emodb_root
from src.data.iemocap_dataset import _resolve_iemocap_root
from src.data.meld_dataset import _resolve_meld_root, has_meld_media
from src.utils.config import (
    apply_dataset_profile,
    hydrate_dataset_config,
    load_config,
    load_dataset_registry,
    save_config,
)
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
    safe_chars = []
    for char in text:
        if char.isalnum() or char in {"-", "_"}:
            safe_chars.append(char)
        else:
            safe_chars.append("_")
    return "_".join(part for part in "".join(safe_chars).split("_") if part)


def grid_combinations(grid: dict | None) -> list[tuple[dict, str]]:
    if not grid:
        return [({}, "")]
    keys = list(grid.keys())
    values = [grid[key] if isinstance(grid[key], list) else [grid[key]] for key in keys]
    combinations = []
    for combo in itertools.product(*values):
        overrides = dict(zip(keys, combo))
        suffix_parts = []
        for key, value, options in zip(keys, combo, values):
            if len(options) == 1:
                continue
            suffix_parts.append(f"{sanitize_name_part(key.split('.')[-1])}_{sanitize_name_part(value)}")
        combinations.append((overrides, "_".join(suffix_parts)))
    return combinations


def model_entries(models_config) -> list[dict]:
    entries = []
    if isinstance(models_config, dict):
        for name, payload in models_config.items():
            if isinstance(payload, str):
                entries.append({"name": name, "base_config": payload})
            else:
                entry = dict(payload)
                entry.setdefault("name", name)
                entries.append(entry)
        return entries

    for payload in models_config:
        if isinstance(payload, str):
            entries.append({"base_config": payload})
        else:
            entries.append(dict(payload))
    return entries


def resolve_test_groups(dataset_name: str, group_spec, registry: dict) -> list:
    if isinstance(group_spec, dict):
        group_spec = group_spec.get(dataset_name, group_spec.get("default", "all"))

    if group_spec is None or group_spec == "all":
        split_config = registry[dataset_name].get("split", {})
        selectable_groups = split_config.get("selectable_groups")
        if not selectable_groups:
            raise ValueError(
                f"Dataset '{dataset_name}' has no split.selectable_groups in the dataset registry. "
                "Set test_groups explicitly in the batch config."
            )
        return list(selectable_groups)

    if isinstance(group_spec, list):
        return list(group_spec)

    return [group_spec]


def prepare_dataset_config(
    base_config: dict,
    dataset_name: str,
    test_group,
    seed,
    run_name: str,
    candidate_name: str,
    overrides: dict | None = None,
) -> dict:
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
    name_prefix = matrix_config.get("name_prefix", "baseline")
    datasets = list(matrix_config["datasets"])
    seeds = list(matrix_config.get("seeds", [42]))
    group_spec = matrix_config.get("test_groups", "all")
    common_overrides = matrix_config.get("overrides", {})
    dataset_overrides = matrix_config.get("dataset_overrides", {})
    candidate_include_seed = bool(matrix_config.get("candidate_include_seed", True))

    for dataset_name in datasets:
        test_groups = resolve_test_groups(str(dataset_name), group_spec, registry)
        split_defaults = registry[str(dataset_name)].get("split", {})
        group_label = sanitize_name_part(split_defaults.get("group_label", split_defaults.get("group_by", "group")))
        for model_entry in model_entries(matrix_config["models"]):
            base_config = load_base_config(base_dir, model_entry["base_config"])
            model_name = model_entry.get("name") or base_config.get("model", {}).get("name")
            if not model_name:
                raise ValueError(f"Model entry for {model_entry['base_config']} must define a name.")
            model_overrides = model_entry.get("overrides", {})
            merged_overrides = {
                **common_overrides,
                **dataset_overrides.get(str(dataset_name), {}),
                **model_overrides,
            }

            for seed in seeds:
                candidate_parts = [name_prefix, dataset_name, model_name]
                if candidate_include_seed:
                    candidate_parts.extend(["seed", seed])
                candidate_name = "_".join(sanitize_name_part(part) for part in candidate_parts)
                for test_group in test_groups:
                    run_parts = [candidate_name]
                    if not candidate_include_seed:
                        run_parts.extend(["seed", seed])
                    run_parts.extend(["test", group_label, test_group])
                    run_name = "_".join(
                        sanitize_name_part(part)
                        for part in run_parts
                    )
                    config = prepare_dataset_config(
                        base_config=base_config,
                        dataset_name=str(dataset_name),
                        test_group=test_group,
                        seed=seed,
                        run_name=run_name,
                        candidate_name=candidate_name,
                        overrides=merged_overrides,
                    )
                    generated_paths.append(write_generated_config(config, generated_dir, run_name))

    return generated_paths


def expand_top_model_sweeps(sweeps_config, base_dir: Path, generated_dir: Path, registry: dict) -> list[Path]:
    generated_paths: list[Path] = []
    for sweep_config in sweeps_config or []:
        if sweep_config.get("enabled", True) is False:
            continue

        dataset_name = str(sweep_config["dataset"])
        base_config = load_base_config(base_dir, sweep_config["base_config"])
        model_name = sweep_config.get("model") or base_config.get("model", {}).get("name")
        if not model_name:
            raise ValueError(f"Top-model sweep for {sweep_config['base_config']} must define a model name.")

        name_prefix = sweep_config.get("name_prefix", f"tune_{dataset_name}_{model_name}")
        seeds = list(sweep_config.get("seeds", [42]))
        test_groups = resolve_test_groups(dataset_name, sweep_config.get("test_groups", "all"), registry)
        split_defaults = registry[dataset_name].get("split", {})
        group_label = sanitize_name_part(split_defaults.get("group_label", split_defaults.get("group_by", "group")))
        base_overrides = sweep_config.get("overrides", {})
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
            merged_overrides = {**base_overrides, **grid_overrides}
            for seed in seeds:
                candidate_parts = [name_prefix, dataset_name, model_name]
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
                    config = prepare_dataset_config(
                        base_config=base_config,
                        dataset_name=dataset_name,
                        test_group=test_group,
                        seed=seed,
                        run_name=run_name,
                        candidate_name=candidate_name,
                        overrides=merged_overrides,
                    )
                    generated_paths.append(write_generated_config(config, generated_dir, run_name))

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
        base_config = load_base_config(base_dir, experiment["base_config"])
        overrides = experiment.get("overrides", {})
        base_config = resolve_config_with_overrides(base_config, overrides)
        set_nested_value(base_config, "experiment.run_name", experiment["name"])
        set_nested_value(base_config, "experiment.candidate_name", experiment.get("candidate_name", experiment["name"]))
        out_path = generated_dir / f"{experiment['name']}.yaml"
        save_config(base_config, out_path)
        generated_paths.append(out_path)

    sweep = batch_config.get("sweep")
    if sweep and sweep.get("enabled", True) is not False:
        base_config = load_base_config(base_dir, sweep["base_config"])
        base_config = resolve_config_with_overrides(base_config, sweep.get("overrides", {}))
        for grid_overrides, suffix in grid_combinations(sweep["grid"]):
            config = deepcopy(base_config)
            apply_overrides(config, grid_overrides)
            run_name = f"{sweep['name_prefix']}_{suffix}"
            run_name = sanitize_name_part(run_name)
            set_nested_value(config, "experiment.run_name", run_name)
            set_nested_value(config, "experiment.candidate_name", run_name)
            out_path = generated_dir / f"{run_name}.yaml"
            save_config(config, out_path)
            generated_paths.append(out_path)

    matrix_config = batch_config.get("matrix")
    if matrix_config:
        generated_paths.extend(expand_matrix_config(matrix_config, base_dir, generated_dir, registry))

    matrices_config = batch_config.get("matrices")
    if matrices_config:
        for matrix in matrices_config:
            generated_paths.extend(expand_matrix_config(matrix, base_dir, generated_dir, registry))

    generated_paths.extend(
        expand_top_model_sweeps(batch_config.get("top_model_sweeps", []), base_dir, generated_dir, registry)
    )

    return generated_paths


def validate_dataset_available(config: dict) -> tuple[bool, str | None]:
    dataset_config = config.get("dataset", {})
    dataset_name = normalize_dataset_name(dataset_config.get("loader") or dataset_config.get("name"))
    dataset_root = dataset_config.get("root")

    try:
        if dataset_name == "iemocap":
            _resolve_iemocap_root(dataset_root)
            return True, None
        if dataset_name == "emodb":
            _resolve_emodb_root(dataset_root)
            return True, None
        if dataset_name == "meld":
            _resolve_meld_root(dataset_root)
            if not has_meld_media(dataset_config):
                return False, "MELD CSV files were found, but no matching audio/video clips were found."
            return True, None
    except FileNotFoundError as exc:
        return False, str(exc)

    return True, None


def filter_missing_dataset_configs(config_paths: list[Path]) -> list[Path]:
    availability_cache: dict[tuple[str, str, str], tuple[bool, str | None]] = {}
    skipped_by_dataset: dict[str, int] = {}
    available_paths: list[Path] = []

    for config_path in config_paths:
        config = hydrate_dataset_config(load_config(config_path))
        dataset_config = config.get("dataset", {})
        dataset_name = normalize_dataset_name(dataset_config.get("loader") or dataset_config.get("name"))
        dataset_root = str(dataset_config.get("root", ""))
        audio_root = str(dataset_config.get("audio_root", ""))
        cache_key = (dataset_name, dataset_root, audio_root)

        if cache_key not in availability_cache:
            availability_cache[cache_key] = validate_dataset_available(config)

        is_available, error_message = availability_cache[cache_key]
        if is_available:
            available_paths.append(config_path)
            continue

        skipped_by_dataset[dataset_name or "unknown"] = skipped_by_dataset.get(dataset_name or "unknown", 0) + 1
        if skipped_by_dataset[dataset_name or "unknown"] == 1:
            print(f"Skipping dataset '{dataset_name}' because it is not available: {error_message}")

    for dataset_name, count in skipped_by_dataset.items():
        print(f"Skipped {count} config(s) for missing dataset '{dataset_name}'.")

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
        completed_dirs = completed_output_dirs_for_config(config_path)
        if completed_dirs:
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
    parser = argparse.ArgumentParser(description="Run multiple SER experiments sequentially.")
    parser.add_argument("--config_dir", type=str, default=None, help="Directory of experiment configs.")
    parser.add_argument("--batch_config", type=str, default=None, help="Batch definition YAML.")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--dry_run", action="store_true", help="Generate configs and print commands without training.")
    parser.add_argument(
        "--start_at",
        type=int,
        default=None,
        help="Start from this 1-based config index after batch generation and missing-dataset filtering.",
    )
    parser.add_argument(
        "--skip_completed",
        action="store_true",
        help="Skip configs whose output folder already has val and test metrics.",
    )
    parser.add_argument(
        "--skip_missing_datasets",
        action="store_true",
        help="Skip configs whose dataset root is not available on this machine.",
    )
    args = parser.parse_args()

    config_paths: list[Path] = []
    if args.config_dir:
        config_dir = Path(args.config_dir)
        config_paths.extend(
            sorted(
                path for path in config_dir.glob("*.yaml")
                if not path.name.startswith("batch") and "_generated" not in path.parts
            )
        )
    if args.batch_config:
        batch_path = Path(args.batch_config)
        batch_config = load_config(batch_path)
        config_paths.extend(expand_batch_config(batch_config, batch_path.parent))

    if not config_paths:
        raise ValueError(
            "No experiment configs found. Use --config_dir or --batch_config, "
            "and make sure the selected batch sections are enabled."
        )

    if args.skip_missing_datasets:
        config_paths = filter_missing_dataset_configs(config_paths)
        if not config_paths:
            raise ValueError("All experiment configs were skipped because their datasets are missing.")

    total_prepared = len(config_paths)
    config_paths = slice_from_start_at(config_paths, args.start_at)

    if args.skip_completed:
        config_paths = filter_completed_configs(config_paths)
        if not config_paths:
            print("No pending configs remain after skipping completed runs.")
            return

    print(f"Prepared {len(config_paths)} experiment config(s).")
    if len(config_paths) != total_prepared:
        print(f"Original prepared count before resume filters: {total_prepared}.")
    for config_path in config_paths:
        command = [args.python, "train.py", "--config", str(config_path)]
        print(f"Running: {' '.join(command)}")
        if args.dry_run:
            continue
        subprocess.run(command, check=True)

    if args.dry_run:
        return

    subprocess.run([args.python, "summarize_results.py", "--results_dir", "outputs"], check=True)


if __name__ == "__main__":
    main()
