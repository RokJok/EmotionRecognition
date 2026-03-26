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
