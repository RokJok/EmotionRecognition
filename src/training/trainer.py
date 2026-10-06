from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import torch
from torch import optim

try:
    from tqdm import tqdm
except Exception:
    class tqdm:
        def __init__(self, iterable, *args, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, *args, **kwargs) -> None:
            return None

from src.training.evaluate import evaluate_split
from src.utils.io import ensure_dir, save_json

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


class TrainingStopRequested(RuntimeError):
    pass


class Trainer:
    def __init__(
        self,
        model,
        config: dict,
        criterion,
        device: torch.device,
        output_dir: Path,
        logger,
    ):
        self.model = model.to(device)
        self.config = config
        self.criterion = criterion
        self.device = device
        self.output_dir = output_dir
        self.logger = logger
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.scaler = self._build_grad_scaler()
        self.history_path = output_dir / "train_history.csv"
        self.metric_name = config["training"].get("early_stopping_metric", "uar")
        self.patience = int(config["training"].get("early_stopping_patience", 5))
        self.save_last_checkpoint = bool(config["training"].get("save_last_checkpoint", False))
        self.best_metric = float("-inf")
        self.start_epoch = 1
        self.status_path = output_dir / "run_status.json"
        self.stop_request_path = output_dir / "stop_requested.json"
        self.last_metrics: dict | None = None
        self.writer = None
        if config.get("logging", {}).get("tensorboard", True) and SummaryWriter is not None:
            tensorboard_dir = ensure_dir(output_dir / "tensorboard")
            try:
                self.writer = SummaryWriter(log_dir=str(tensorboard_dir))
            except Exception as exc:
                logger.warning("TensorBoard logging disabled because the writer could not start: %s", exc)
        self._init_history_file()
        self._write_status(state="initialized", current_epoch=0)

    def _build_optimizer(self):
        optimizer_config = self.config["optimizer"]
        if optimizer_config["name"].lower() == "adam":
            return optim.Adam(
                self.model.parameters(),
                lr=float(optimizer_config["lr"]),
                weight_decay=float(optimizer_config.get("weight_decay", 0.0)),
            )
        raise ValueError(f"Unsupported optimizer: {optimizer_config['name']}")

    def _build_scheduler(self):
        scheduler_config = self.config.get("scheduler", {})
        if not scheduler_config or scheduler_config.get("name", "none") == "none":
            return None
        name = scheduler_config["name"].lower()
        if name == "reduce_on_plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=float(scheduler_config.get("factor", 0.5)),
                patience=int(scheduler_config.get("patience", 2)),
                min_lr=float(scheduler_config.get("min_lr", 1e-6)),
            )
        if name == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=int(scheduler_config.get("step_size", 5)),
                gamma=float(scheduler_config.get("gamma", 0.5)),
            )
        raise ValueError(f"Unsupported scheduler: {scheduler_config['name']}")

    def _build_grad_scaler(self):
        amp_enabled = self.device.type == "cuda" and self.config["training"].get("mixed_precision", True)
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler("cuda", enabled=amp_enabled)
        return torch.cuda.amp.GradScaler(enabled=amp_enabled)

    def _init_history_file(self) -> None:
        if self.history_path.exists():
            return
        with self.history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "val_accuracy",
                    "val_uar",
                    "val_macro_f1",
                    "learning_rate",
                    "epoch_seconds",
                ],
            )
            writer.writeheader()

    def _append_history(self, row: dict) -> None:
        with self.history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "val_accuracy",
                    "val_uar",
                    "val_macro_f1",
                    "learning_rate",
                    "epoch_seconds",
                ],
            )
            writer.writerow(row)

    def _add_scalar(self, tag: str, value: float, epoch: int) -> None:
        if self.writer is None:
            return
        try:
            self.writer.add_scalar(tag, value, epoch)
        except Exception as exc:
            self.logger.warning("TensorBoard logging disabled after write failure: %s", exc)
            self.writer = None

    def _save_checkpoint(self, path: Path, epoch: int, metric_value: float) -> None:
        torch.save(
            {
                "epoch": epoch,
                "best_metric": metric_value,
                "config": self.config,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict() if self.scheduler is not None else None,
            },
            path,
        )

    def _load_checkpoint(self, checkpoint_path: str | None) -> None:
        if checkpoint_path is None:
            return
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        if self.scheduler is not None and checkpoint.get("scheduler_state") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.best_metric = float(checkpoint.get("best_metric", self.best_metric))
        self.start_epoch = int(checkpoint.get("epoch", 0)) + 1
        self.logger.info("Resumed training from %s at epoch %d", checkpoint_path, self.start_epoch)
        self._write_status(state="resumed", current_epoch=self.start_epoch - 1)

    def _stop_requested(self) -> bool:
        return self.stop_request_path.exists()

    def _raise_if_stop_requested(self) -> None:
        if self._stop_requested():
            raise TrainingStopRequested("Training stop requested from the dashboard.")

    def _write_status(self, state: str, current_epoch: int, last_metrics: dict | None = None) -> None:
        if state in {"initialized", "resumed", "running"} and self._stop_requested():
            state = "stopping"
        payload = {
            "state": state,
            "current_epoch": current_epoch,
            "target_epochs": int(self.config["training"]["epochs"]),
            "best_metric_name": self.metric_name,
            "best_metric_value": None if self.best_metric == float("-inf") else self.best_metric,
            "output_dir": str(self.output_dir.resolve()),
            "device": str(self.device),
            "pid": os.getpid(),
        }
        if last_metrics is not None:
            payload["last_metrics"] = last_metrics
        try:
            save_json(payload, self.status_path)
        except PermissionError as exc:
            self.logger.warning(
                "Could not update run status because the file remained locked after retries: %s",
                exc,
            )

    def train_epoch(self, dataloader, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        amp_enabled = self.device.type == "cuda" and self.config["training"].get("mixed_precision", True)
        gradient_clip = float(self.config["training"].get("gradient_clip", 0.0))

        self._raise_if_stop_requested()
        progress = tqdm(dataloader, desc=f"Epoch {epoch} [train]", leave=False)
        for batch in progress:
            self._raise_if_stop_requested()
            inputs = batch["inputs"].to(self.device)
            labels = batch["labels"].to(self.device)
            lengths = batch["lengths"].to(self.device)
            padding_mask = batch["padding_mask"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=amp_enabled):
                outputs = self.model(inputs=inputs, lengths=lengths, padding_mask=padding_mask)
                logits = outputs["logits"]
                loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            if gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.item()) * labels.size(0)
            total_samples += labels.size(0)
            progress.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(total_samples, 1)

    def fit(self, train_loader, val_loader, resume_from: str | None = None) -> str:
        self._load_checkpoint(resume_from)
        epochs = int(self.config["training"]["epochs"])
        epochs_without_improvement = 0
        class_names = self.config["dataset"]["classes"]
        self._write_status(state="running", current_epoch=self.start_epoch - 1)
        last_completed_epoch = self.start_epoch - 1
        final_state = "finished"

        try:
            for epoch in range(self.start_epoch, epochs + 1):
                self._raise_if_stop_requested()
                epoch_start = time.perf_counter()
                train_loss = self.train_epoch(train_loader, epoch)
                val_results = evaluate_split(
                    model=self.model,
                    dataloader=val_loader,
                    device=self.device,
                    criterion=self.criterion,
                    class_names=class_names,
                    use_amp=self.config["training"].get("mixed_precision", True),
                )
                val_metric = float(val_results["metrics"][self.metric_name])
                learning_rate = float(self.optimizer.param_groups[0]["lr"])

                if self.scheduler is not None:
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_metric)
                    else:
                        self.scheduler.step()
                epoch_seconds = time.perf_counter() - epoch_start

                history_row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_results["loss"],
                    "val_accuracy": val_results["metrics"]["accuracy"],
                    "val_uar": val_results["metrics"]["uar"],
                    "val_macro_f1": val_results["metrics"]["macro_f1"],
                    "learning_rate": learning_rate,
                    "epoch_seconds": epoch_seconds,
                }
                self._append_history(history_row)

                self.last_metrics = {
                    "train_loss": train_loss,
                    "val_loss": val_results["loss"],
                    "val_accuracy": val_results["metrics"]["accuracy"],
                    "val_uar": val_results["metrics"]["uar"],
                    "val_macro_f1": val_results["metrics"]["macro_f1"],
                    "learning_rate": learning_rate,
                    "epoch_seconds": epoch_seconds,
                }

                if self.writer is not None:
                    self._add_scalar("loss/train", train_loss, epoch)
                    self._add_scalar("loss/val", val_results["loss"], epoch)
                    self._add_scalar("metrics/val_accuracy", val_results["metrics"]["accuracy"], epoch)
                    self._add_scalar("metrics/val_uar", val_results["metrics"]["uar"], epoch)
                    self._add_scalar("metrics/val_macro_f1", val_results["metrics"]["macro_f1"], epoch)

                if self.save_last_checkpoint:
                    self._save_checkpoint(self.output_dir / "last.pt", epoch=epoch, metric_value=val_metric)
                if val_metric > self.best_metric:
                    self.best_metric = val_metric
                    epochs_without_improvement = 0
                    self._save_checkpoint(self.output_dir / "best.pt", epoch=epoch, metric_value=val_metric)
                else:
                    epochs_without_improvement += 1

                self.logger.info(
                    "Epoch %d | train_loss=%.4f val_loss=%.4f val_acc=%.4f val_uar=%.4f val_macro_f1=%.4f lr=%.6f seconds=%.2f",
                    epoch,
                    train_loss,
                    val_results["loss"],
                    val_results["metrics"]["accuracy"],
                    val_results["metrics"]["uar"],
                    val_results["metrics"]["macro_f1"],
                    learning_rate,
                    epoch_seconds,
                )
                self._write_status(
                    state="running",
                    current_epoch=epoch,
                    last_metrics=self.last_metrics,
                )
                last_completed_epoch = epoch

                if epochs_without_improvement >= self.patience:
                    self.logger.info("Early stopping triggered after %d epochs without improvement.", epochs_without_improvement)
                    self._write_status(
                        state="stopped_early",
                        current_epoch=epoch,
                        last_metrics=self.last_metrics,
                    )
                    final_state = "stopped_early"
                    break

            if final_state == "finished":
                self._write_status(
                    state="finished",
                    current_epoch=min(last_completed_epoch, epochs),
                    last_metrics=self.last_metrics,
                )
        except TrainingStopRequested:
            self.logger.info("Training stop requested. Exiting after epoch %d.", last_completed_epoch)
            self._write_status(
                state="stopped",
                current_epoch=last_completed_epoch,
                last_metrics=self.last_metrics,
            )
            final_state = "stopped"
        finally:
            if self.writer is not None:
                self.writer.close()

        return final_state
