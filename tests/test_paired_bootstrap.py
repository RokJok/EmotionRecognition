import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score

from scripts.paired_bootstrap import align, bootstrap_p_value, bootstrap_uar, holm, weighted_uar


def _frame(labels, predictions):
    ids = [f"u{i}" for i in range(len(labels))]
    return pd.DataFrame({"true_label_id": labels, "pred_label_id": predictions}, index=ids)


def test_weighted_uar_matches_sklearn_on_the_resampled_rows():
    rng = np.random.default_rng(1)
    labels, predictions = rng.integers(0, 4, 200), rng.integers(0, 4, (3, 200))
    weights = rng.multinomial(200, np.full(200, 1 / 200), size=2)
    result = weighted_uar(weights.astype(float), labels, predictions)
    for b in range(2):
        rows = np.repeat(np.arange(200), weights[b])
        for s in range(3):
            assert result[b, s] == pytest.approx(recall_score(labels[rows], predictions[s, rows], average="macro"))


def test_holm_matches_hand_computed_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_identical_systems_show_no_difference_and_better_system_does():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 3, 300)
    noisy = np.where(rng.random(300) < 0.5, labels, (labels + 1) % 3)
    systems = {
        "noisy": {("1", 0): _frame(labels, noisy)},
        "copy": {("1", 0): _frame(labels, noisy).sample(frac=1, random_state=0)},
        "perfect": {("1", 0): _frame(labels, labels)},
    }
    point, samples = bootstrap_uar(align(systems), resamples=500, seed=0)
    assert np.allclose(samples["copy"], samples["noisy"])
    assert bootstrap_p_value(samples["copy"] - samples["noisy"]) == 1.0
    assert point["perfect"] == pytest.approx(1.0)
    assert bootstrap_p_value(samples["perfect"] - samples["noisy"]) < 0.01


def test_align_rejects_mismatched_labels():
    systems = {"a": {("1", 0): _frame([0, 1], [0, 1])}, "b": {("1", 0): _frame([1, 1], [0, 1])}}
    with pytest.raises(ValueError, match="labels differ"):
        align(systems)
