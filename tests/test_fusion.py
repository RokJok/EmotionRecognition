import pytest
import torch

from fusion.cache import masked_average_pool, utterance_probabilities
from fusion.data import PairedSplit
from fusion.models import CrossModalAttentionFusion, GMUFusion, LowRankFusion, build_fusion_head, modality_keep_masks
from fusion.training import classification_scores, predict, train_head

CPU = torch.device("cpu")
COMMON = {"dropout": 0.2, "modality_dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 32}
CONFIGS = {
    "concat": {"hidden_dim": 32, "num_layers": 2},
    "gate": {"hidden_dim": 16, "gate": "vector"},
    "lmf": {"rank": 2, "output_dim": 16},
    "xatt": {"d_model": 16, "num_heads": 2, "num_layers": 1, "audio_downsampling": 8, "direction": "both", "pooling": "mean_max"},
}


def _entries(ids, labels, dim, shift=0.0, seed=0):
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, 9, (len(ids),), generator=generator)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)])
    labels = torch.tensor(labels)
    sequence = torch.randn(int(offsets[-1]), dim, generator=generator)
    sequence[:, 0] += shift * labels.repeat_interleave(lengths)
    embedding = torch.stack([sequence[a:b].mean(0) for a, b in zip(offsets[:-1], offsets[1:])])
    return {"ids": ids, "labels": labels, "embedding": embedding, "sequence": sequence.half(), "offsets": offsets, "logits": torch.randn(len(ids), 2, generator=generator)}


def _split(n=64, seed=0):
    ids = [f"u{i}" for i in range(n)]
    labels = [i % 2 for i in range(n)]
    audio_ids = [u for i, u in enumerate(ids) for _ in range(1 + i % 3)]
    audio_labels = [labels[int(u[1:])] for u in audio_ids]
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    text = _entries([ids[i] for i in order], [labels[i] for i in order], 12, shift=4.0, seed=seed + 1)
    return PairedSplit(_entries(audio_ids, audio_labels, 8, shift=4.0, seed=seed), text, CPU, True), text


class _Fold:
    classes = ["a", "b"]
    audio_dim = audio_sequence_dim = 8
    text_dim = text_sequence_dim = 12

    def __init__(self):
        self.splits = {"train": _split(n=512, seed=0)[0], "val": _split(n=512, seed=5)[0]}


def test_masked_average_pool_ignores_padding():
    sequence = torch.tensor([[1.0, 3.0, 5.0, 99.0, 99.0]])[..., None]
    pooled, lengths = masked_average_pool(sequence, torch.tensor([3]), 2)
    assert lengths.tolist() == [2]
    assert pooled[0, :2, 0].tolist() == [2.0, 5.0]


def test_utterance_probabilities_average_chunks():
    split = {"ids": ["a", "a", "b"], "labels": torch.tensor([1, 1, 0]), "logits": torch.tensor([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])}
    ids, labels, probabilities = utterance_probabilities(split)
    assert ids == ["a", "b"] and labels.tolist() == [1, 0]
    assert torch.allclose(probabilities, torch.tensor([[0.75, 0.25], [0.0, 1.0]]))


def test_paired_split_matches_text_to_audio_by_id_and_logs_drops():
    split, text = _split()
    chunks = torch.arange(len(split.chunk_utterance))
    batch = split.inputs(chunks, None)
    for chunk in (0, 5, 40):
        utterance_id = split.ids[int(split.chunk_utterance[chunk])]
        assert torch.equal(batch["text"][chunk], text["embedding"][text["ids"].index(utterance_id)])
    audio = _entries(["x", "y", "y"], [0, 1, 1], 8)
    partial = PairedSplit(audio, _entries(["y", "z"], [1, 0], 12), CPU, True)
    assert (partial.ids, partial.dropped_audio_only, partial.dropped_text_only) == (["y"], ["x"], ["z"])
    assert torch.equal(partial.inputs(torch.tensor([1]), None)["audio"][0], audio["embedding"][2])
    with pytest.raises(ValueError, match="labels differ"):
        PairedSplit(audio, _entries(["y"], [0], 12), CPU, False)


def test_random_chunks_pick_each_utterance_once_and_reach_every_chunk():
    split, _ = _split()
    seen = set()
    for _ in range(60):
        chunks = split.random_chunks()
        assert sorted(split.chunk_utterance[chunks].tolist()) == list(range(len(split)))
        seen |= set(chunks.tolist())
    assert seen == set(range(len(split.chunk_utterance)))


def test_modality_dropout_never_drops_both():
    audio, text = modality_keep_masks(20_000, 0.2, True, CPU)
    assert ((audio + text) >= 1).all()
    assert 1 - audio.mean().item() == pytest.approx(0.1, abs=0.015)
    assert 1 - text.mean().item() == pytest.approx(0.1, abs=0.015)
    assert modality_keep_masks(4, 0.2, False, CPU) is None


def test_low_rank_fusion_equals_the_explicit_tensor_product():
    model = LowRankFusion(3, 4, 2, {**COMMON, "rank": 2, "output_dim": 5}).eval()
    audio, text = torch.randn(6, 3), torch.randn(6, 4)
    a1 = torch.cat([model.audio_norm(audio), torch.ones(6, 1)], 1)
    t1 = torch.cat([model.text_norm(text), torch.ones(6, 1)], 1)
    factor_a = torch.cat([model.audio_factor.weight, model.audio_factor.bias[:, None]], 1).view(2, 5, 4)
    factor_t = torch.cat([model.text_factor.weight, model.text_factor.bias[:, None]], 1).view(2, 5, 5)
    weight = torch.einsum("r,rdi,rdj->dij", model.rank_weights, factor_a, factor_t)
    fused = torch.einsum("dij,bi,bj->bd", weight, a1, t1) + model.bias
    assert torch.allclose(model(audio, text)["logits"], model.classifier(fused), atol=1e-5)


def test_gate_is_one_value_per_sample_between_zero_and_one():
    model = GMUFusion(8, 12, 2, {**COMMON, "hidden_dim": 16, "gate": "scalar"}).eval()
    gate = model(torch.randn(5, 8), torch.randn(5, 12))["gate"]
    assert gate.shape == (5,) and ((gate > 0) & (gate < 1)).all()


@pytest.mark.parametrize("direction", ["both", "text_to_audio"])
@pytest.mark.parametrize("pooling", ["mean", "mean_max"])
def test_cross_attention_ignores_padding(direction, pooling):
    config = {**COMMON, **CONFIGS["xatt"], "direction": direction, "pooling": pooling}
    model = CrossModalAttentionFusion(8, 12, 2, config).eval()
    audio, text = torch.randn(1, 5, 8), torch.randn(1, 3, 12)
    short = model(audio, text, torch.zeros(1, 5, dtype=torch.bool), torch.zeros(1, 3, dtype=torch.bool))["logits"]
    padded_audio, padded_text = torch.cat([audio, torch.randn(1, 4, 8)], 1), torch.cat([text, torch.randn(1, 2, 12)], 1)
    padded = model(padded_audio, padded_text, torch.arange(9)[None] >= 5, torch.arange(5)[None] >= 3)["logits"]
    assert torch.allclose(short, padded, atol=1e-5)


@pytest.mark.parametrize("method", list(CONFIGS))
def test_training_learns_is_reproducible_and_restores_the_best_epoch(method):
    fold, config = _Fold(), {**COMMON, **CONFIGS[method]}
    model, result = train_head(method, config, fold, seed=13)
    assert result["val_uar"] > 0.9
    val = fold.splits["val"]
    predictions = predict(model, val, 8 if method == "xatt" else None).argmax(-1)
    assert classification_scores(val.labels, predictions, 2)["uar"] == pytest.approx(result["val_uar"])
    assert train_head(method, config, fold, seed=13)[1]["history"] == result["history"]


def test_scores_match_the_project_metrics():
    from src.training.metrics import compute_classification_metrics

    labels, predictions = torch.randint(0, 4, (200,)), torch.randint(0, 4, (200,))
    scores = classification_scores(labels, predictions, 4)
    expected = compute_classification_metrics(labels.tolist(), predictions.tolist(), class_names=list("abcd"))
    for name in ("uar", "accuracy", "macro_f1"):
        assert scores[name] == pytest.approx(expected[name])


def test_expected_max_starts_at_the_mean_and_matches_brute_force():
    import itertools

    import numpy as np

    from scripts.summarize_fusion_f2a import expected_max

    values = np.array([0.3, 0.1, 0.6])
    curve = expected_max(values)
    assert curve[0] == pytest.approx(values.mean())
    assert curve[1] == pytest.approx(np.mean([max(pair) for pair in itertools.product(values, repeat=2)]))


def test_runner_covers_every_fold_and_resumes(tmp_path, monkeypatch):
    import json
    import sys

    import yaml

    from scripts import run_fusion_f2a

    configs = [{"id": f"concat_{i}", **COMMON, **CONFIGS["concat"]} for i in range(2)]
    batch = {"folds": {"toy": {"groups": ["1", "2"], "seeds": [13, 42]}}, "methods": {"concat": configs}}
    (tmp_path / "batch.yaml").write_text(yaml.safe_dump(batch), encoding="utf-8")
    calls = []

    class Fold:
        def __init__(self, *args, splits, **kwargs):
            assert "test" not in splits
            self.splits = {}

    monkeypatch.setattr(run_fusion_f2a, "PairedFold", Fold)
    monkeypatch.setattr(
        run_fusion_f2a, "train_head",
        lambda method, config, fold, seed: (calls.append(config), (None, {"val_uar": 0.5, "best_epoch": 1, "epochs": 1, "parameters": 1, "seconds": 0.0}))[1],
    )
    monkeypatch.setattr(sys, "argv", ["run", "--config", str(tmp_path / "batch.yaml"), "--output_dir", str(tmp_path / "out")])
    run_fusion_f2a.main()
    rows = [json.loads(line) for line in (tmp_path / "out" / "runs_0of1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len({(row["group"], row["seed"], row["config_id"]) for row in rows}) == len(rows) == 8
    assert all("id" not in row["config"] for row in rows)
    run_fusion_f2a.main()  # everything is done, so nothing is trained again
    assert len(calls) == 8
