from __future__ import annotations

from dataclasses import dataclass

from sklearn.model_selection import train_test_split


@dataclass
class SplitInfo:
    train_indices: list[int]
    val_indices: list[int]
    test_indices: list[int]
    split_mode: str
    details: dict

    def to_dict(self) -> dict:
        return {
            "train_indices": self.train_indices,
            "val_indices": self.val_indices,
            "test_indices": self.test_indices,
            "split_mode": self.split_mode,
            "details": self.details,
        }
def _filter_indices_by_group(items: list[dict], group_by: str, groups: list) -> list[int]:
    group_set = {str(group) for group in groups}
    return [idx for idx, item in enumerate(items) if str(item.get(group_by)) in group_set]


def _build_group_lists_split(items: list[dict], split_config: dict) -> SplitInfo:
    group_by = str(split_config["group_by"])
    group_label = str(split_config.get("group_label", group_by))
    train_groups = list(split_config["train_groups"])
    val_groups = list(split_config["val_groups"])
    test_groups = list(split_config["test_groups"])

    details = {
        "group_by": group_by,
        "group_label": group_label,
        "train_groups": train_groups,
        "val_groups": val_groups,
        "test_groups": test_groups,
    }
    if group_by == "session":
        details["train_sessions"] = train_groups
        details["val_sessions"] = val_groups
        details["test_sessions"] = test_groups

    return SplitInfo(
        train_indices=sorted(_filter_indices_by_group(items, group_by, train_groups)),
        val_indices=sorted(_filter_indices_by_group(items, group_by, val_groups)),
        test_indices=sorted(_filter_indices_by_group(items, group_by, test_groups)),
        split_mode="group_lists",
        details=details,
    )


def _build_group_holdout_split(items: list[dict], split_config: dict, seed: int, stratify: bool) -> SplitInfo:
    group_by = str(split_config["group_by"])
    group_label = str(split_config.get("group_label", group_by))
    test_group = split_config["test_group"]
    val_groups = split_config.get("val_groups")

    test_indices = _filter_indices_by_group(items, group_by, [test_group])
    candidate_train_indices = [
        idx for idx, item in enumerate(items) if str(item.get(group_by)) != str(test_group)
    ]

    if val_groups:
        val_indices = _filter_indices_by_group(items, group_by, list(val_groups))
        val_index_set = set(val_indices)
        train_indices = [idx for idx in candidate_train_indices if idx not in val_index_set]
    else:
        val_ratio = float(split_config.get("val_ratio", 0.1))
        labels = [items[idx]["label_id"] for idx in candidate_train_indices]
        split_kwargs = {
            "test_size": val_ratio,
            "random_state": seed,
        }
        if stratify:
            split_kwargs["stratify"] = labels
        try:
            train_indices, val_indices = train_test_split(candidate_train_indices, **split_kwargs)
        except ValueError:
            split_kwargs.pop("stratify", None)
            train_indices, val_indices = train_test_split(candidate_train_indices, **split_kwargs)

    details = {
        "group_by": group_by,
        "group_label": group_label,
        "test_group": test_group,
        "val_groups": val_groups,
        "val_ratio": split_config.get("val_ratio", 0.1),
    }
    if group_by == "session":
        details["test_session"] = test_group
        details["val_sessions"] = val_groups

    return SplitInfo(
        train_indices=sorted(train_indices),
        val_indices=sorted(val_indices),
        test_indices=sorted(test_indices),
        split_mode="group_holdout",
        details=details,
    )


def build_splits(items: list[dict], split_config: dict, seed: int) -> SplitInfo:
    mode = split_config["mode"]
    stratify = bool(split_config.get("stratify", True))

    if mode == "group_lists":
        return _build_group_lists_split(items, split_config)

    if mode == "group_holdout":
        return _build_group_holdout_split(items, split_config, seed=seed, stratify=stratify)

    if mode == "session_lists":
        return _build_group_lists_split(
            items,
            {
                "group_by": "session",
                "group_label": "session",
                "train_groups": list(split_config["train_sessions"]),
                "val_groups": list(split_config["val_sessions"]),
                "test_groups": list(split_config["test_sessions"]),
            },
        )

    if mode == "loso":
        return _build_group_holdout_split(
            items,
            {
                "group_by": "session",
                "group_label": "session",
                "test_group": int(split_config["test_session"]),
                "val_groups": split_config.get("val_sessions"),
                "val_ratio": split_config.get("val_ratio", 0.1),
            },
            seed=seed,
            stratify=stratify,
        )

    raise ValueError(f"Unsupported split mode: {mode}")
