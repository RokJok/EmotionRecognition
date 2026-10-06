import pytest

from src.data.splits import build_splits


def _session_items():
    items = []
    for session in [1, 2, 3, 4, 5]:
        for index in range(4):
            items.append({"session": session, "label_id": index % 2, "utterance_id": f"s{session}_{index}"})
    return items


def _sessions(items, indices):
    return {items[index]["session"] for index in indices}


def test_iemocap_nested_group_validation_has_no_session_overlap():
    items = _session_items()
    split = build_splits(
        items,
        {
            "mode": "group_holdout",
            "group_by": "session",
            "group_label": "session",
            "test_group": 5,
            "selectable_groups": [1, 2, 3, 4, 5],
            "validation_strategy": "nested_group",
            "val_ratio": 0.1,
            "stratify": True,
        },
        seed=13,
    )
    train_sessions = _sessions(items, split.train_indices)
    val_sessions = _sessions(items, split.val_indices)
    test_sessions = _sessions(items, split.test_indices)
    assert test_sessions == {5}
    assert val_sessions == {1}
    assert train_sessions == {2, 3, 4}
    assert train_sessions.isdisjoint(val_sessions)
    assert train_sessions.isdisjoint(test_sessions)
    assert val_sessions.isdisjoint(test_sessions)
    assert split.details["validation_strategy"] == "nested_group"


def test_legacy_random_stratified_and_single_fold_modes_still_work():
    items = _session_items()
    for strategy in ["random_stratified", "single_fold"]:
        split = build_splits(
            items,
            {
                "mode": "group_holdout",
                "group_by": "session",
                "test_group": 5,
                "validation_strategy": strategy,
                "val_ratio": 0.25,
                "stratify": True,
            },
            seed=42,
        )
        assert _sessions(items, split.test_indices) == {5}
        assert not set(split.train_indices).intersection(split.val_indices)
        assert not set(split.train_indices).intersection(split.test_indices)
        assert not set(split.val_indices).intersection(split.test_indices)
        assert split.details["validation_strategy"] == strategy


def test_predefined_split_requires_non_empty_partitions():
    with pytest.raises(ValueError, match="requires non-empty"):
        build_splits(
            [{"split": "train", "label_id": 0}, {"split": "test", "label_id": 0}],
            {"mode": "predefined", "split_field": "split", "train_value": "train", "val_value": "dev", "test_value": "test"},
            seed=1,
        )
