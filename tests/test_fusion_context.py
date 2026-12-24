import numpy as np
import pandas as pd
import pytest
import torch

from fusion.context import ContextSplit
from fusion.context_models import build_context_model
from scripts.build_turn_index import iemocap_speaker
from scripts.paired_bootstrap import bootstrap_uar, dialogue_codes

AUDIO_DIM, TEXT_DIM, CLASSES = 6, 10, 4
CONFIG = {"hidden_dim": 16, "dropout": 0.0, "context_dropout": 0.0, "context_length": 3, "num_layers": 1, "num_heads": 2}


def _split(seed: int = 0) -> ContextSplit:
    """Two dialogues, A (5 turns) and B (4 turns), listed out of order, with speakers F/M."""
    turns = pd.DataFrame({
        "utterance_id": ["A_F0", "A_M0", "A_F1", "A_M1", "A_F2", "B_M0", "B_F0", "B_M1", "B_F1"],
        "dialogue": ["A"] * 5 + ["B"] * 4,
        "speaker": ["F", "M", "F", "M", "F", "M", "F", "M", "F"],
        "order": [0, 1, 2, 3, 4, 0, 1, 2, 3],
    })
    ids = ["B_F1", "A_F2", "A_F0", "B_M0", "A_M1", "A_M0", "B_M1", "A_F1", "B_F0"]
    generator = torch.Generator().manual_seed(seed)
    return ContextSplit(ids, torch.randint(0, CLASSES, (9,), generator=generator), torch.randn(9, AUDIO_DIM, generator=generator),
                        torch.randn(9, TEXT_DIM, generator=generator), turns)


def _context_ids(split: ContextSplit, mode: str, k: int, utterance: str) -> list:
    index, _, _ = split.layout(mode, k)
    return [split.ids[j] if j >= 0 else None for j in index[split.ids.index(utterance)].tolist()]


def test_past_context_is_earlier_turns_of_the_same_dialogue_in_time_order():
    split = _split()
    assert _context_ids(split, "past", 3, "A_F2") == ["A_M0", "A_F1", "A_M1"]
    assert _context_ids(split, "past", 3, "A_M0") == [None, None, "A_F0"]
    assert _context_ids(split, "past", 3, "B_M0") == [None, None, None]
    assert _context_ids(split, "past", 3, "B_F1") == ["B_M0", "B_F0", "B_M1"]


def test_context_never_holds_the_current_or_a_later_turn_or_another_dialogue():
    split = _split()
    for mode in ("past", "same_speaker", "other_speaker"):
        index, _, distance = split.layout(mode, 5)
        for i, row in enumerate(index.tolist()):
            for slot, j in enumerate(row):
                if j < 0:
                    continue
                assert split.dialogue[j] == split.dialogue[i]
                assert split.order[j] < split.order[i]
                assert distance[i, slot] >= 1


def test_distance_counts_back_from_the_previous_turn():
    split = _split()
    _, _, distance = split.layout("past", 3)
    assert distance[split.ids.index("A_F2")].tolist() == [3, 2, 1]
    assert distance[split.ids.index("A_M0")].tolist() == [0, 0, 1]


def test_speaker_modes_and_same_speaker_flags():
    split = _split()
    assert _context_ids(split, "same_speaker", 3, "A_F2") == [None, "A_F0", "A_F1"]
    assert _context_ids(split, "other_speaker", 3, "A_F2") == [None, "A_M0", "A_M1"]
    index, same, _ = split.layout("past", 3)
    row = split.ids.index("A_F2")
    assert same[row].tolist() == [False, True, False]  # A_M0, A_F1, A_M1 seen from F


def test_past_future_adds_later_turns_after_the_past_slots():
    split = _split()
    assert _context_ids(split, "past_future", 2, "A_F1") == ["A_F0", "A_M0", "A_M1", "A_F2"]
    assert _context_ids(split, "past_future", 2, "A_F2") == ["A_F1", "A_M1", None, None]


def test_shuffled_context_comes_from_other_dialogues_and_is_fixed_per_seed():
    split = _split()
    past, _, _ = split.layout("past", 3)
    shuffled, _, _ = split.layout("shuffled", 3, seed=7)
    assert torch.equal(shuffled < 0, past < 0)
    for i, row in enumerate(shuffled.tolist()):
        assert all(split.dialogue[j] != split.dialogue[i] for j in row if j >= 0)
    again = _split().layout("shuffled", 3, seed=7)[0]
    assert torch.equal(shuffled, again)


def test_iemocap_speaker_is_the_person_talking_not_the_recording():
    assert iemocap_speaker("Ses01F_impro01_M003") == "M"
    assert iemocap_speaker("Ses01M_script01_1_F000") == "F"
    with pytest.raises(ValueError):
        iemocap_speaker("Ses01F_impro01_X003")


@pytest.mark.parametrize("name", ["ctx_gru", "ctx_attn"])
def test_models_ignore_whatever_is_in_padded_slots(name):
    torch.manual_seed(0)
    split = _split()
    model = build_context_model(name, AUDIO_DIM, TEXT_DIM, CLASSES, CONFIG).eval()
    rows = torch.arange(len(split))
    batch = split.inputs(rows, "past", 3)
    noisy = dict(batch)
    padding = batch["context_padding"][..., None]
    noisy["context_audio"] = torch.where(padding, torch.randn_like(batch["context_audio"]) * 100, batch["context_audio"])
    noisy["context_text"] = torch.where(padding, torch.randn_like(batch["context_text"]) * 100, batch["context_text"])
    assert torch.allclose(model(**batch)["logits"], model(**noisy)["logits"], atol=1e-5)


@pytest.mark.parametrize("name", ["ctx_gru", "ctx_attn"])
def test_turns_without_context_work_and_context_changes_the_output(name):
    torch.manual_seed(0)
    split = _split()
    model = build_context_model(name, AUDIO_DIM, TEXT_DIM, CLASSES, CONFIG).eval()
    logits = model(**split.inputs(torch.arange(len(split)), "past", 3))["logits"]
    assert torch.isfinite(logits).all()
    with_context = model(**split.inputs(torch.arange(len(split)), "past", 3))["logits"]
    shuffled = model(**split.inputs(torch.arange(len(split)), "shuffled", 3, seed=1))["logits"]
    has_context = (split.layout("past", 3)[0] >= 0).any(1)
    assert not torch.allclose(with_context[has_context], shuffled[has_context])
    assert torch.allclose(with_context[~has_context], shuffled[~has_context])


def test_ctx_none_output_does_not_depend_on_the_context():
    torch.manual_seed(0)
    split = _split()
    model = build_context_model("ctx_none", AUDIO_DIM, TEXT_DIM, CLASSES, CONFIG).eval()
    rows = torch.arange(len(split))
    a = model(**split.inputs(rows, "past", 3))["logits"]
    b = model(**split.inputs(rows, "shuffled", 3, seed=3))["logits"]
    c = model(**split.inputs(rows, "past", 0))["logits"]
    assert torch.equal(a, b) and torch.equal(a, c)


def test_text_and_audio_only_models_ignore_the_other_modality():
    torch.manual_seed(0)
    split = _split()
    rows = torch.arange(len(split))
    for modalities, ignored in (("text", "audio"), ("audio", "text")):
        model = build_context_model("ctx_gru", AUDIO_DIM, TEXT_DIM, CLASSES, {**CONFIG, "modalities": modalities}).eval()
        batch = split.inputs(rows, "past", 3)
        changed = {**batch, ignored: torch.randn_like(batch[ignored]), f"context_{ignored}": torch.randn_like(batch[f"context_{ignored}"])}
        assert torch.allclose(model(**batch)["logits"], model(**changed)["logits"])


def test_dialogue_codes_strip_the_last_id_part():
    codes = dialogue_codes(["Ses01F_impro01_F000", "Ses01F_impro01_M000", "Ses01F_script01_1_F000", "test_dia3_utt2", "test_dia3_utt0"])
    assert codes[0] == codes[1] != codes[2] and codes[3] == codes[4] != codes[0]


def test_dialogue_bootstrap_keeps_the_point_estimate_and_widens_with_clustered_errors():
    rng = np.random.default_rng(0)
    dialogues, per = 40, 10
    labels = rng.integers(0, 4, dialogues * per)
    good = rng.random(dialogues) < 0.5  # whole dialogues right or wrong: strongly clustered errors
    correct = np.repeat(good, per)
    a = np.where(correct, labels, (labels + 1) % 4)[None].repeat(3, 0)
    b = np.where(~correct, labels, (labels + 1) % 4)[None].repeat(3, 0)
    ids = np.array([f"d{d}_u{u}" for d in range(dialogues) for u in range(per)])
    aligned = {"1": {"labels": labels, "predictions": {"a": a, "b": b}, "ids": ids}}
    point_u, samples_u = bootstrap_uar(aligned, 400, 0)
    point_d, samples_d = bootstrap_uar(aligned, 400, 0, unit="dialogues")
    assert point_u == point_d
    assert np.std(samples_d["a"] - samples_d["b"]) > 2 * np.std(samples_u["a"] - samples_u["b"])
