"""F5d: probability input, fixed standardisation, cross-validated training on the validation session."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import fusion.context_training as training
from fusion.context import PROBABILITY_FLOOR, ContextSplit
from fusion.context_models import build_context_model
from scripts.paired_bootstrap import subset_rows

CLASSES = 4
CONFIG = {"hidden_dim": 8, "dropout": 0.0, "context_dropout": 0.0, "context_length": 3, "lr": 1e-2, "weight_decay": 0.0,
          "batch_size": 16, "input_norm": "standard"}


def _split(dialogues: int = 10, turns_each: int = 6, seed: int = 0) -> ContextSplit:
    rows = [(f"D{d}_{'FM'[t % 2]}{t:03d}", f"D{d}", "FM"[t % 2], t) for d in range(dialogues) for t in range(turns_each)]
    turns = pd.DataFrame(rows, columns=["utterance_id", "dialogue", "speaker", "order"])
    generator = torch.Generator().manual_seed(seed)
    n = len(rows)
    labels = torch.arange(n) % CLASSES
    audio = torch.randn(n, CLASSES, generator=generator) * 3 + 5  # far from zero mean / unit sd, so standardisation matters
    text = torch.randn(n, CLASSES, generator=generator) - 2
    return ContextSplit(turns["utterance_id"].tolist(), labels, audio, text, turns)


def _fold(split: ContextSplit):
    return SimpleNamespace(splits={"val": split}, classes=[str(c) for c in range(CLASSES)], audio_dim=CLASSES, text_dim=CLASSES)


def test_dialogue_parts_never_split_a_dialogue_and_leave_every_turn_out_once():
    split = _split()
    held_count = np.zeros(len(split), int)
    for train_rows, held_rows in split.dialogue_parts(5):
        assert {split.dialogue[i] for i in train_rows}.isdisjoint({split.dialogue[i] for i in held_rows})
        assert sorted(train_rows + held_rows) == list(range(len(split)))
        held_count[held_rows] += 1
    assert (held_count == 1).all()


def test_subset_keeps_context_layout_and_refuses_partial_dialogues():
    split = _split()
    rows = [i for i, name in enumerate(split.dialogue) if name in ("D1", "D4")]
    subset = split.subset(rows)
    full_index, _, _ = split.layout("past", 3)
    sub_index, _, _ = subset.layout("past", 3)
    to_id = lambda ids, index: [[ids[j] if j >= 0 else None for j in row] for row in index.tolist()]  # noqa: E731
    assert to_id(subset.ids, sub_index) == [to_id(split.ids, full_index[[i]])[0] for i in sorted(rows)]
    with pytest.raises(ValueError):
        split.subset(rows[:-1])


def test_probability_input_has_four_audio_and_four_text_values_per_turn():
    ids = ["u0", "u1", "u2"]
    turns = pd.DataFrame({"utterance_id": ids, "dialogue": ["d"] * 3, "speaker": ["F", "M", "F"], "order": [0, 1, 2]})
    labels = torch.tensor([0, 1, 2])
    audio = {"ids": ["u0", "u0", "u1", "u2", "u2"], "logits": torch.randn(5, CLASSES), "labels": torch.tensor([0, 0, 1, 2, 2])}
    text = {"ids": ids, "logits": torch.randn(3, CLASSES), "labels": labels}
    split = ContextSplit.from_probabilities(SimpleNamespace(ids=ids, labels=labels), audio, text, turns)
    assert split.audio.shape == (3, CLASSES) and split.text.shape == (3, CLASSES)
    first = torch.softmax(audio["logits"][:2], -1).mean(0)  # u0 has two chunks: probabilities are averaged, then logged
    assert torch.allclose(split.audio[0], torch.log(first + PROBABILITY_FLOOR))
    assert torch.allclose(split.text[2], torch.log(torch.softmax(text["logits"][2], -1) + PROBABILITY_FLOOR))


def test_standardisation_uses_only_training_turns_inside_cross_validation(monkeypatch):
    monkeypatch.setattr(training, "EPOCHS", 3)
    split = _split()
    seen = []
    original = training._train_fixed_epochs

    def spy(model_name, config, train, *args, **kwargs):
        model, losses = original(model_name, config, train, *args, **kwargs)
        seen.append((list(train.ids), model.turn.audio_norm.mean.clone(), train.audio.mean(0)))
        return model, losses

    monkeypatch.setattr(training, "_train_fixed_epochs", spy)
    model, result, held = training.train_context_cv("ctx_gru", CONFIG, _fold(split), seed=0)
    assert len(seen) == 5 + 1
    for (train_ids, fitted_mean, train_mean), (_, held_rows) in zip(seen, split.dialogue_parts(5)):
        assert set(train_ids).isdisjoint({split.ids[i] for i in held_rows})
        assert torch.allclose(fitted_mean, train_mean)
    assert len(seen[-1][0]) == len(split)  # the final model is trained on the whole session
    assert torch.allclose(model.turn.audio_norm.mean, split.audio.mean(0))
    assert held.shape == (len(split), CLASSES) and torch.allclose(held.sum(1), torch.ones(len(split)))
    assert 1 <= result["best_epoch"] <= 3 and len(result["cv_curve"]) == 3


def test_held_out_predictions_come_from_models_that_never_saw_those_turns(monkeypatch):
    """Left-out probabilities are filled part by part, so each row is written exactly once, by its own part's model."""
    monkeypatch.setattr(training, "EPOCHS", 2)
    split = _split()
    writes = np.zeros(len(split), int)
    original = training.predict

    def counting_predict(model, data, *args, **kwargs):
        if len(data) != len(split):
            for utterance_id in data.ids:
                writes[split.ids.index(utterance_id)] += 1
        return original(model, data, *args, **kwargs)

    monkeypatch.setattr(training, "predict", counting_predict)
    training.train_context_cv("ctx_none", CONFIG, _fold(split), seed=0)
    assert (writes == 2).all()  # once per epoch, by one part only


def test_none_with_standardised_probabilities_ignores_context():
    split = _split()
    model = build_context_model("ctx_none", CLASSES, CLASSES, CLASSES, CONFIG).eval()
    model.turn.fit_standardisation(split.audio, split.text)
    rows = torch.arange(len(split))
    batch = split.inputs(rows, "past", 3)
    other = {**batch, "context_audio": torch.randn_like(batch["context_audio"]), "context_text": torch.randn_like(batch["context_text"])}
    assert torch.equal(model(**batch)["logits"], model(**other)["logits"])


def test_standardise_is_fixed_and_saved_with_the_model():
    split = _split()
    model = build_context_model("ctx_gru", CLASSES, CLASSES, CLASSES, CONFIG)
    model.turn.fit_standardisation(split.audio, split.text)
    standardised = model.turn.audio_norm(split.audio)
    assert torch.allclose(standardised.mean(0), torch.zeros(CLASSES), atol=1e-5)
    assert torch.allclose(standardised.std(0, unbiased=False), torch.ones(CLASSES), atol=1e-4)
    assert {"turn.audio_norm.mean", "turn.audio_norm.sd", "turn.text_norm.mean", "turn.text_norm.sd"} <= set(model.state_dict())
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in model.modules())


def test_logreg_features_add_the_mean_of_the_same_speakers_previous_three_turns():
    split = _split(dialogues=1, turns_each=10)
    features = training.logreg_features(split, "same_speaker", 3)
    current = torch.cat([split.audio, split.text], 1).numpy()
    assert features.shape == (10, 16)
    np.testing.assert_allclose(features[:, :8], current, rtol=1e-6)
    np.testing.assert_allclose(features[0, 8:], 0.0)  # no earlier turn by F
    np.testing.assert_allclose(features[8, 8:], current[[2, 4, 6]].mean(0), rtol=1e-5)  # F turns 2, 4, 6 before turn 8


def test_logreg_cv_returns_held_out_probabilities_and_a_c_from_the_grid():
    split = _split()
    model, result, held = training.train_logreg_cv({"c_grid": [0.01, 1.0]}, _fold(split))
    assert result["best_c"] in (0.01, 1.0)
    assert held.shape == (len(split), CLASSES)
    assert model.predict_proba(split).shape == (len(split), CLASSES)


def test_bootstrap_subset_selects_improvised_or_scripted_turns():
    frame = pd.DataFrame({"utterance_id": ["Ses01F_impro01_F000", "Ses01F_script01_1_M000", "Ses01M_impro02_M001"], "x": [1, 2, 3]})
    assert subset_rows(frame, "improvised")["x"].tolist() == [1, 3]
    assert subset_rows(frame, "scripted")["x"].tolist() == [2]
    assert subset_rows(frame, "all") is frame
