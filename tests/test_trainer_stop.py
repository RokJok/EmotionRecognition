import json
import logging

import torch
from torch import nn

from src.training.trainer import Trainer


class DummyModel(nn.Module):
    def __init__(self, input_features: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(input_features, num_classes)

    def forward(self, inputs, lengths, padding_mask):
        pooled = inputs.mean(dim=1)
        return {"logits": self.classifier(pooled)}


def test_trainer_stops_when_stop_request_exists(tmp_path):
    (tmp_path / "stop_requested.json").write_text('{"requested_at":"2026-03-16T12:00:00"}', encoding="utf-8")

    config = {
        "training": {
            "epochs": 3,
            "mixed_precision": False,
            "early_stopping_patience": 2,
            "early_stopping_metric": "uar",
        },
        "optimizer": {"name": "adam", "lr": 1e-3},
        "dataset": {"classes": ["neutral", "happy"]},
        "logging": {"tensorboard": False},
    }
    trainer = Trainer(
        model=DummyModel(input_features=4, num_classes=2),
        config=config,
        criterion=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
        output_dir=tmp_path,
        logger=logging.getLogger("trainer-stop-test"),
    )

    batch = {
        "inputs": torch.randn(2, 3, 4),
        "labels": torch.tensor([0, 1]),
        "lengths": torch.tensor([3, 3]),
        "padding_mask": torch.zeros(2, 3, dtype=torch.bool),
    }

    final_state = trainer.fit(train_loader=[batch], val_loader=[batch])

    assert final_state == "stopped"

    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert status["state"] == "stopped"
    assert status["current_epoch"] == 0


def test_locked_run_status_file_does_not_abort_training_state_update(tmp_path, monkeypatch, caplog):
    config = {
        "training": {
            "epochs": 1,
            "mixed_precision": False,
            "early_stopping_patience": 1,
            "early_stopping_metric": "uar",
        },
        "optimizer": {"name": "adam", "lr": 1e-3},
        "dataset": {"classes": ["neutral", "happy"]},
        "logging": {"tensorboard": False},
    }
    logger = logging.getLogger("trainer-status-lock-test")
    trainer = Trainer(
        model=DummyModel(input_features=4, num_classes=2),
        config=config,
        criterion=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
        output_dir=tmp_path,
        logger=logger,
    )

    def locked_status_write(payload, path):
        raise PermissionError(13, "run_status.json is locked", path)

    monkeypatch.setattr("src.training.trainer.save_json", locked_status_write)

    with caplog.at_level(logging.WARNING, logger=logger.name):
        trainer._write_status(state="stopped_early", current_epoch=1)

    assert "file remained locked after retries" in caplog.text
