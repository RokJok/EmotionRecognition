from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from src.utils.config import hydrate_dataset_config, load_config, save_config
from src.utils.io import ensure_dir


def set_nested_value(config: dict, dotted_key: str, value) -> None:
    keys = dotted_key.split(".")
    cursor = config
    for key in keys[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[keys[-1]] = value


def expand_batch_config(batch_config: dict, base_dir: Path) -> list[Path]:
    generated_dir = base_dir / "_generated"
    ensure_dir(generated_dir)
    generated_paths: list[Path] = []

    for experiment in batch_config.get("experiments", []):
        base_config = hydrate_dataset_config(load_config(base_dir / experiment["base_config"]))
        overrides = experiment.get("overrides", {})
        for dotted_key, value in overrides.items():
            set_nested_value(base_config, dotted_key, value)
        base_config["experiment"]["run_name"] = experiment["name"]
        out_path = generated_dir / f"{experiment['name']}.yaml"
        save_config(base_config, out_path)
        generated_paths.append(out_path)

    sweep = batch_config.get("sweep")
    if sweep:
        base_config = hydrate_dataset_config(load_config(base_dir / sweep["base_config"]))
        keys = list(sweep["grid"].keys())
        values = [sweep["grid"][key] for key in keys]
        for combo in itertools.product(*values):
            config = deepcopy(base_config)
            suffix_parts = []
            for key, value in zip(keys, combo):
                set_nested_value(config, key, value)
                suffix_parts.append(f"{key.split('.')[-1]}_{value}")
            run_name = f"{sweep['name_prefix']}_{'_'.join(str(part) for part in suffix_parts)}"
            config["experiment"]["run_name"] = run_name.replace("/", "_")
            out_path = generated_dir / f"{run_name}.yaml"
            save_config(config, out_path)
            generated_paths.append(out_path)
    return generated_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multiple SER experiments sequentially.")
    parser.add_argument("--config_dir", type=str, default=None, help="Directory of experiment configs.")
    parser.add_argument("--batch_config", type=str, default=None, help="Batch definition YAML.")
    parser.add_argument("--python", type=str, default=sys.executable)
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
        raise ValueError("No experiment configs found. Use --config_dir or --batch_config.")

    for config_path in config_paths:
        command = [args.python, "train.py", "--config", str(config_path)]
        print(f"Running: {' '.join(command)}")
        subprocess.run(command, check=True)

    subprocess.run([args.python, "summarize_results.py", "--results_dir", "outputs"], check=True)


if __name__ == "__main__":
    main()
