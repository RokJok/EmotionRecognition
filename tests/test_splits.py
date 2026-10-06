from src.data.splits import build_splits


def _items():
    items = []
    for session in [1, 2, 3, 4, 5]:
        for label in [0, 1]:
            for _ in range(3):
                items.append({"session": session, "label_id": label})
    return items


def test_loso_excludes_test_session():
    items = _items()
    split = build_splits(
        items,
        split_config={"mode": "loso", "test_session": 5, "val_ratio": 0.2, "stratify": True},
        seed=42,
    )
    assert all(items[idx]["session"] != 5 for idx in split.train_indices)
    assert all(items[idx]["session"] != 5 for idx in split.val_indices)
    assert all(items[idx]["session"] == 5 for idx in split.test_indices)


def test_session_list_split_uses_requested_sessions():
    items = _items()
    split = build_splits(
        items,
        split_config={
            "mode": "session_lists",
            "train_sessions": [1, 2, 3],
            "val_sessions": [4],
            "test_sessions": [5],
        },
        seed=42,
    )
    assert all(items[idx]["session"] in [1, 2, 3] for idx in split.train_indices)
    assert all(items[idx]["session"] == 4 for idx in split.val_indices)
    assert all(items[idx]["session"] == 5 for idx in split.test_indices)


def test_group_holdout_excludes_requested_speaker():
    items = []
    for speaker in ["03", "08", "09"]:
        for label in [0, 1]:
            for _ in range(3):
                items.append({"speaker": speaker, "label_id": label})

    split = build_splits(
        items,
        split_config={
            "mode": "group_holdout",
            "group_by": "speaker",
            "group_label": "speaker",
            "test_group": "03",
            "val_ratio": 0.2,
            "stratify": True,
        },
        seed=42,
    )

    assert all(items[idx]["speaker"] != "03" for idx in split.train_indices)
    assert all(items[idx]["speaker"] != "03" for idx in split.val_indices)
    assert all(items[idx]["speaker"] == "03" for idx in split.test_indices)


def test_group_holdout_defaults_to_nested_group_validation():
    items = []
    for speaker in ["03", "08", "09"]:
        for label in [0, 1]:
            for _ in range(3):
                items.append({"speaker": speaker, "label_id": label})

    split = build_splits(
        items,
        split_config={
            "mode": "group_holdout",
            "group_by": "speaker",
            "group_label": "speaker",
            "test_group": "03",
            "selectable_groups": ["03", "08", "09"],
            "stratify": True,
        },
        seed=42,
    )

    train_speakers = {items[idx]["speaker"] for idx in split.train_indices}
    val_speakers = {items[idx]["speaker"] for idx in split.val_indices}
    test_speakers = {items[idx]["speaker"] for idx in split.test_indices}
    assert train_speakers == {"09"}
    assert val_speakers == {"08"}
    assert test_speakers == {"03"}
    assert split.details["validation_strategy"] == "nested_group"


def test_group_holdout_keeps_legacy_random_stratified_validation_flag():
    items = []
    for speaker in ["03", "08", "09"]:
        for label in [0, 1]:
            for _ in range(8):
                items.append({"speaker": speaker, "label_id": label})

    split = build_splits(
        items,
        split_config={
            "mode": "group_holdout",
            "group_by": "speaker",
            "group_label": "speaker",
            "test_group": "03",
            "validation_strategy": "random_stratified",
            "val_ratio": 0.5,
            "stratify": True,
        },
        seed=42,
    )

    train_speakers = {items[idx]["speaker"] for idx in split.train_indices}
    val_speakers = {items[idx]["speaker"] for idx in split.val_indices}
    assert "03" not in train_speakers | val_speakers
    assert train_speakers & val_speakers
    assert split.details["validation_strategy"] == "random_stratified"


def test_predefined_split_uses_official_values():
    items = [
        {"split": "train", "label_id": 0},
        {"split": "train", "label_id": 1},
        {"split": "dev", "label_id": 0},
        {"split": "test", "label_id": 1},
    ]

    split = build_splits(
        items,
        split_config={
            "mode": "predefined",
            "split_field": "split",
            "train_value": "train",
            "val_value": "dev",
            "test_value": "test",
        },
        seed=42,
    )

    assert split.train_indices == [0, 1]
    assert split.val_indices == [2]
    assert split.test_indices == [3]
    assert split.split_mode == "predefined"
