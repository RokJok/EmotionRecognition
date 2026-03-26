import torch
from torch import nn

from src.training.evaluate import evaluate_split


class MeanLogitModel(nn.Module):
    def forward(self, inputs, lengths, padding_mask):
        return {"logits": inputs.mean(dim=1)}


def test_evaluate_split_aggregates_chunk_predictions_by_utterance():
    model = MeanLogitModel()
    criterion = nn.CrossEntropyLoss()
    batch = {
        "inputs": torch.tensor(
            [
                [[0.0, 2.0]],
                [[0.0, 1.0]],
                [[2.0, 0.0]],
            ],
            dtype=torch.float32,
        ),
        "labels": torch.tensor([1, 1, 0], dtype=torch.long),
        "lengths": torch.tensor([1, 1, 1], dtype=torch.long),
        "padding_mask": torch.zeros(3, 1, dtype=torch.bool),
        "metadata": [
            {
                "utterance_id": "utt_a",
                "session": 1,
                "speaker": "Ses01F",
                "dialogue_id": "dialog_a",
                "raw_label": "hap",
                "label_name": "happy",
                "audio_path": "a.wav",
                "segment_index": 0,
                "segment_count": 2,
                "segment_start_seconds": 0.0,
                "segment_end_seconds": 8.0,
            },
            {
                "utterance_id": "utt_a",
                "session": 1,
                "speaker": "Ses01F",
                "dialogue_id": "dialog_a",
                "raw_label": "hap",
                "label_name": "happy",
                "audio_path": "a.wav",
                "segment_index": 1,
                "segment_count": 2,
                "segment_start_seconds": 8.0,
                "segment_end_seconds": 11.5,
            },
            {
                "utterance_id": "utt_b",
                "session": 1,
                "speaker": "Ses01M",
                "dialogue_id": "dialog_b",
                "raw_label": "ang",
                "label_name": "angry",
                "audio_path": "b.wav",
                "segment_index": 0,
                "segment_count": 1,
                "segment_start_seconds": 0.0,
                "segment_end_seconds": 3.2,
            },
        ],
    }

    results = evaluate_split(
        model=model,
        dataloader=[batch],
        device=torch.device("cpu"),
        criterion=criterion,
        class_names=["angry", "happy"],
        use_amp=False,
    )

    assert results["metrics"]["accuracy"] == 1.0
    assert len(results["predictions"]) == 2
    assert results["predictions"][0]["utterance_id"] == "utt_a"
    assert results["predictions"][0]["num_chunks"] == 2
    assert results["predictions"][0]["pred_label_name"] == "happy"
    assert results["predictions"][1]["utterance_id"] == "utt_b"
    assert results["predictions"][1]["num_chunks"] == 1


def test_evaluate_split_supports_metadata_without_session_field():
    model = MeanLogitModel()
    criterion = nn.CrossEntropyLoss()
    batch = {
        "inputs": torch.tensor([[[0.0, 2.0]]], dtype=torch.float32),
        "labels": torch.tensor([1], dtype=torch.long),
        "lengths": torch.tensor([1], dtype=torch.long),
        "padding_mask": torch.zeros(1, 1, dtype=torch.bool),
        "metadata": [
            {
                "utterance_id": "03a01Fa",
                "speaker": "03",
                "text_code": "a01",
                "variant": "a",
                "raw_label": "F",
                "label_name": "happiness",
                "audio_path": "03a01Fa.wav",
            }
        ],
    }

    results = evaluate_split(
        model=model,
        dataloader=[batch],
        device=torch.device("cpu"),
        criterion=criterion,
        class_names=["anger", "happiness"],
        use_amp=False,
    )

    assert len(results["predictions"]) == 1
    prediction = results["predictions"][0]
    assert prediction["utterance_id"] == "03a01Fa"
    assert prediction["session"] is None
    assert prediction["speaker"] == "03"
    assert prediction["text_code"] == "a01"
    assert prediction["variant"] == "a"
