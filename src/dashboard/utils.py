from __future__ import annotations

import json
import os
import subprocess
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.utils.config import apply_dataset_profile, hydrate_dataset_config, load_config, save_config
from src.utils.io import ensure_dir, save_json


ACTIVE_RUN_STATES = {"launching", "initialized", "resumed", "running"}
PENDING_STOP_STATES = {"stopping"}
STOPPABLE_RUN_STATES = {"launching", "initialized", "resumed", "running"}
TERMINAL_RUN_STATES = {"finished", "stopped_early", "stopped"}
NON_TERMINAL_RUN_STATES = ACTIVE_RUN_STATES | PENDING_STOP_STATES


def _slugify_run_name_part(value: str | None) -> str:
    text = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(value or "").strip())
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_") or "run"


def build_dashboard_run_name(model_name: str, dataset_name: str | None = None, now: datetime | None = None) -> str:
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    parts = [_slugify_run_name_part(dataset_name), _slugify_run_name_part(model_name), "dashboard", timestamp]
    return "_".join(part for part in parts if part)


def build_split_selector(split_config: dict) -> dict:
    split_config = split_config or {}
    mode = str(split_config.get("mode", "") or "").lower()

    if "test_group" in split_config or mode == "group_holdout":
        selector_label = split_config.get("selector_label")
        if selector_label is None:
            group_label = str(split_config.get("group_label", split_config.get("group_by", "group"))).replace("_", " ")
            selector_label = f"Test {group_label}"
        options = list(split_config.get("selectable_groups", []))
        value = split_config.get("test_group")
        if value is not None and value not in options:
            options.append(value)
        return {
            "label": str(selector_label),
            "summary_label": str(selector_label),
            "options": options,
            "value": value,
            "override_key": "split.test_group",
        }

    options = list(split_config.get("selectable_groups", [1, 2, 3, 4, 5]))
    value = split_config.get("test_session", options[0] if options else 5)
    return {
        "label": "Test session",
        "summary_label": "Test session",
        "options": options,
        "value": value,
        "override_key": "split.test_session",
    }


def get_dataset_display_name(config: dict | None) -> str:
    dataset_config = (config or {}).get("dataset", {})
    return str(
        dataset_config.get("display_name")
        or dataset_config.get("name")
        or "N/A"
    )


def get_split_target_details(config: dict | None) -> tuple[str, str]:
    split_selector = build_split_selector((config or {}).get("split", {}))
    split_config = (config or {}).get("split", {})
    value = split_config.get("test_group", split_config.get("test_session", "N/A"))
    return split_selector["summary_label"], str(value)


def get_recommended_launcher_hyperparameters(base_config: dict) -> dict:
    config = hydrate_dataset_config(base_config or {})
    model_config = config.get("model", {})
    optimizer_config = config.get("optimizer", {})
    training_config = config.get("training", {})
    features_config = config.get("features", {})
    dataset_config = config.get("dataset", {})
    split_selector = build_split_selector(config.get("split", {}))
    spec_augment_config = features_config.get("spec_augment", {})

    hidden_parameter = "hidden_size" if "hidden_size" in model_config else "projection_dim"
    hidden_label = "Hidden size" if hidden_parameter == "hidden_size" else "Projection dim"

    return {
        "model_name": model_config.get("name", "model"),
        "dataset_name": dataset_config.get("name"),
        "dataset_display_name": dataset_config.get("display_name", dataset_config.get("name", "dataset")),
        "default_run_name": build_dashboard_run_name(
            model_config.get("name", "model"),
            dataset_config.get("name"),
        ),
        "split_label": split_selector["label"],
        "split_options": split_selector["options"],
        "split_value": split_selector["value"],
        "split_override_key": split_selector["override_key"],
        "learning_rate": float(optimizer_config.get("lr", 0.001)),
        "batch_size": int(training_config.get("batch_size", 16)),
        "dropout": float(model_config.get("classifier_dropout", 0.3)),
        "weighted_sampler": bool(training_config.get("use_weighted_sampler", False)),
        "n_mels": int(features_config.get("n_mels", 64)),
        "max_duration": float(features_config.get("max_duration_seconds", 8.0)),
        "specaugment_enabled": bool(spec_augment_config.get("enabled", False)),
        "epochs": int(training_config.get("epochs", 25)),
        "early_patience": int(training_config.get("early_stopping_patience", 6)),
        "class_weight_mode": "balanced" if training_config.get("class_weights") == "balanced" else "none",
        "hidden_parameter": hidden_parameter,
        "hidden_label": hidden_label,
        "hidden_value": int(model_config.get(hidden_parameter, 128)),
    }


def detect_runtime_devices() -> dict:
    info = {
        "cuda_available": False,
        "devices": [],
        "options": [
            {"label": "Auto (prefer GPU if available)", "value": None},
            {"label": "CPU", "value": "cpu"},
        ],
        "summary": "CUDA is unavailable in the current Python environment, so Auto will fall back to CPU.",
    }
    try:
        import torch
    except Exception:
        info["summary"] = "PyTorch is unavailable in the dashboard environment, so GPU detection could not be completed."
        return info

    if not torch.cuda.is_available():
        return info

    devices = []
    for index in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(index)
        devices.append(
            {
                "index": index,
                "name": name,
                "label": f"GPU {index}: {name}",
                "value": f"cuda:{index}",
            }
        )

    info["cuda_available"] = True
    info["devices"] = devices
    info["options"].extend({"label": device["label"], "value": device["value"]} for device in devices)
    info["summary"] = "CUDA ready: " + ", ".join(device["name"] for device in devices)
    return info


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def tail_text(path: Path, lines: int = 40) -> str:
    if not path.exists():
        return ""
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        content = handle.readlines()
    return "".join(content[-lines:])


def _latest_existing_mtime(paths: list[Path]) -> datetime | None:
    existing_mtimes = [path.stat().st_mtime for path in paths if path.exists()]
    if not existing_mtimes:
        return None
    return datetime.fromtimestamp(max(existing_mtimes))


def set_nested_value(config: dict, dotted_key: str, value) -> None:
    keys = dotted_key.split(".")
    cursor = config
    for key in keys[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[keys[-1]] = value


def build_dashboard_config(
    base_config_path: Path,
    overrides: dict,
    output_path: Path,
    dataset_name: str | None = None,
) -> Path:
    config = deepcopy(load_config(base_config_path))
    if dataset_name:
        config = apply_dataset_profile(config, dataset_name)
    else:
        config = hydrate_dataset_config(config)
    for key, value in overrides.items():
        set_nested_value(config, key, value)
    config = hydrate_dataset_config(config)
    save_config(config, output_path)
    return output_path


def _parse_pid(raw_pid) -> int | None:
    if raw_pid is None:
        return None
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def _is_process_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    if os.name == "nt":
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}"],
            capture_output=True,
            text=True,
            check=False,
        )
        output = completed.stdout.lower()
        return completed.returncode == 0 and str(pid) in output and "no tasks are running" not in output

    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def normalize_run_status(run_dir: Path, status: dict | None) -> dict:
    normalized = dict(status or {})
    state = str(normalized.get("state", "unknown")).lower()
    if state not in NON_TERMINAL_RUN_STATES:
        return normalized

    pid = _parse_pid(normalized.get("pid"))
    if pid is None or _is_process_alive(pid):
        return normalized

    normalized["state"] = "stopped"
    return normalized


def request_stop_run(run_dir: Path, status: dict | None = None) -> dict:
    run_dir = ensure_dir(run_dir)
    save_json({"requested_at": datetime.now().isoformat(timespec="seconds")}, run_dir / "stop_requested.json")

    current_status = status or read_json(run_dir / "run_status.json") or {}
    current_state = str(current_status.get("state", "stopping"))
    if current_state not in TERMINAL_RUN_STATES:
        current_status = {
            **current_status,
            "state": "stopping",
            "current_epoch": int(current_status.get("current_epoch", 0) or 0),
            "target_epochs": int(current_status.get("target_epochs", 0) or 0),
            "output_dir": str(run_dir.resolve()),
        }
        save_json(current_status, run_dir / "run_status.json")
    return current_status


def collect_runs(outputs_dir: Path) -> list[dict]:
    runs = []
    if not outputs_dir.exists():
        return runs

    for run_dir in sorted(path for path in outputs_dir.iterdir() if path.is_dir()):
        if run_dir.name == "dashboard_configs":
            continue
        has_run_artifacts = any(
            (run_dir / candidate).exists()
            for candidate in ["config_resolved.yaml", "train_history.csv", "run_status.json"]
        )
        if not has_run_artifacts:
            continue
        config = read_json(run_dir / "config_resolved.json")
        if config is None and (run_dir / "config_resolved.yaml").exists():
            config = load_config(run_dir / "config_resolved.yaml")
        status_path = run_dir / "run_status.json"
        status = normalize_run_status(run_dir, read_json(status_path) or {})
        if status_path.exists():
            persisted_status = read_json(status_path) or {}
            if status != persisted_status:
                save_json(status, status_path)
        history = read_csv(run_dir / "train_history.csv")
        val_metrics = read_json(run_dir / "evaluation" / "val" / "metrics.json")
        test_metrics = read_json(run_dir / "evaluation" / "test" / "metrics.json")
        updated_at = _latest_existing_mtime(
            [
                run_dir / "run_status.json",
                run_dir / "train_history.csv",
                run_dir / "logs" / "train.log",
                run_dir / "evaluation" / "val" / "metrics.json",
                run_dir / "evaluation" / "test" / "metrics.json",
                run_dir / "config_resolved.yaml",
            ]
        )
        runs.append(
            {
                "run_name": run_dir.name,
                "run_dir": run_dir,
                "config": config or {},
                "status": status,
                "history": history,
                "updated_at": updated_at,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "log_tail": tail_text(run_dir / "logs" / "train.log"),
                "val_predictions": read_csv(run_dir / "evaluation" / "val" / "predictions.csv"),
                "test_predictions": read_csv(run_dir / "evaluation" / "test" / "predictions.csv"),
                "val_per_class": read_csv(run_dir / "evaluation" / "val" / "per_class_metrics.csv"),
                "test_per_class": read_csv(run_dir / "evaluation" / "test" / "per_class_metrics.csv"),
            }
        )
    runs.sort(key=lambda run: run.get("updated_at") or datetime.min, reverse=True)
    return runs


def get_run_progress(status: dict | None, history: pd.DataFrame, config: dict | None = None) -> dict:
    status = status or {}
    config = config or {}

    history_epoch = 0
    if not history.empty and "epoch" in history.columns:
        epoch_values = pd.to_numeric(history["epoch"], errors="coerce").dropna()
        if not epoch_values.empty:
            history_epoch = int(epoch_values.max())

    raw_current_epoch = status.get("current_epoch")
    current_epoch = int(raw_current_epoch) if raw_current_epoch is not None else 0
    current_epoch = max(current_epoch, history_epoch)

    raw_target_epochs = status.get("target_epochs", config.get("training", {}).get("epochs"))
    target_epochs = int(raw_target_epochs) if raw_target_epochs is not None else 0

    state = str(status.get("state", "unknown"))
    if state == "finished" and target_epochs > 0:
        current_epoch = max(current_epoch, target_epochs)

    if target_epochs > 0:
        fraction = min(max(current_epoch / target_epochs, 0.0), 1.0)
        label = f"{state.replace('_', ' ').title()} | epoch {current_epoch}/{target_epochs}"
    else:
        fraction = 0.0
        label = f"{state.replace('_', ' ').title()} | epoch {current_epoch}"

    return {
        "state": state,
        "current_epoch": current_epoch,
        "target_epochs": target_epochs,
        "fraction": fraction,
        "label": label,
    }


def runs_to_dataframe(runs: list[dict], split_name: str = "test") -> pd.DataFrame:
    rows = []
    for run in runs:
        metrics_payload = run.get(f"{split_name}_metrics")
        config = run.get("config", {})
        status = run.get("status", {})
        progress = get_run_progress(status, run.get("history", pd.DataFrame()), config=config)
        if metrics_payload is None:
            metrics = {}
        else:
            metrics = metrics_payload.get("metrics", {})
        rows.append(
            {
                "run_name": run["run_name"],
                "dataset": get_dataset_display_name(config),
                "model": config.get("model", {}).get("name"),
                "split_mode": config.get("split", {}).get("mode"),
                "split_target": str(
                    config.get("split", {}).get("test_group", config.get("split", {}).get("test_session", "N/A"))
                ),
                "state": status.get("state", "unknown"),
                "current_epoch": progress["current_epoch"],
                "target_epochs": progress["target_epochs"],
                "progress": progress["fraction"],
                "loss": metrics_payload.get("loss") if metrics_payload is not None else None,
                "accuracy": metrics.get("accuracy"),
                "uar": metrics.get("uar"),
                "macro_f1": metrics.get("macro_f1"),
                "updated_at": run.get("updated_at"),
                "run_dir": str(run["run_dir"].resolve()),
            }
        )
    return pd.DataFrame(rows)


def generate_tuning_hints(history: pd.DataFrame) -> list[str]:
    if history.empty or len(history) < 3:
        return ["Run a few epochs first so the dashboard can infer useful tuning hints from the curves."]

    hints = []
    latest = history.iloc[-1]
    best_uar = history["val_uar"].max()
    recent_uar_span = history["val_uar"].tail(min(5, len(history))).max() - history["val_uar"].tail(min(5, len(history))).min()

    if latest["train_loss"] < history.iloc[0]["train_loss"] and latest["val_loss"] > history["val_loss"].min() * 1.05:
        hints.append("Validation loss is drifting upward while training loss keeps falling. Try higher dropout, stronger SpecAugment, or weighted sampling.")
    if recent_uar_span < 0.01 and latest["val_uar"] < best_uar + 1e-8:
        hints.append("Validation UAR has mostly plateaued. Try a smaller learning rate, a different scheduler, or a larger hidden dimension.")
    if latest["learning_rate"] >= 1e-3 and latest["val_accuracy"] < 0.5:
        hints.append("The learning rate may be aggressive for this run. A value like 5e-4 or 8e-4 is worth testing.")
    if latest["val_uar"] >= best_uar - 0.01 and latest["epoch"] == history["epoch"].max():
        hints.append("The run is still close to its best score at the latest epoch. If overfitting is not obvious, try a few more epochs.")
    if not hints:
        hints.append("The curves look fairly stable. Compare class-wise recall in the confusion matrix and tune class weighting or label setup next.")
    return hints
