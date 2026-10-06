from __future__ import annotations

from dataclasses import dataclass
import random

try:
    from sklearn.model_selection import train_test_split
except Exception:
    train_test_split = None


def _fallback_train_test_split(indices: list[int], test_size: float, random_state: int, stratify: list | None = None):
    rng = random.Random(random_state)
    if not indices:
        return [], []

    if stratify is None:
        shuffled = list(indices)
        rng.shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * float(test_size))))
        val_indices = shuffled[:val_count]
        train_indices = shuffled[val_count:]
        return train_indices, val_indices

    labels_by_index = dict(zip(indices, stratify))
    train_indices: list[int] = []
    val_indices: list[int] = []
    for label in sorted(set(stratify), key=str):
        label_indices = [idx for idx in indices if labels_by_index[idx] == label]
        rng.shuffle(label_indices)
        val_count = max(1, int(round(len(label_indices) * float(test_size))))
        val_indices.extend(label_indices[:val_count])
        train_indices.extend(label_indices[val_count:])
    return train_indices, val_indices


def _train_test_split(indices: list[int], **split_kwargs):
    if train_test_split is not None:
        return train_test_split(indices, **split_kwargs)
    return _fallback_train_test_split(
        indices,
        test_size=float(split_kwargs.get("test_size", 0.1)),
        random_state=int(split_kwargs.get("random_state", 0)),
        stratify=split_kwargs.get("stratify"),
    )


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


def _normalize_group(value) -> str:
    return str(value)


def _unique_groups(items: list[dict], group_by: str) -> list:
    groups = []
    seen: set[str] = set()
    for item in items:
        group = item.get(group_by)
        key = _normalize_group(group)
        if key in seen:
            continue
        seen.add(key)
        groups.append(group)
    return groups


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


def _choose_nested_val_group(items: list[dict], split_config: dict, group_by: str, test_group):
    selectable_groups = split_config.get("selectable_groups")
    if selectable_groups is None:
        selectable_groups = _unique_groups(items, group_by)
    selectable_groups = list(selectable_groups)
    candidate_groups = [group for group in selectable_groups if _normalize_group(group) != _normalize_group(test_group)]
    if not candidate_groups:
        raise ValueError(
            f"Cannot build nested validation split for test {group_by}={test_group}; "
            "at least one additional validation group is required."
        )

    test_key = _normalize_group(test_group)
    selectable_keys = [_normalize_group(group) for group in selectable_groups]
    if test_key in selectable_keys:
        start_index = selectable_keys.index(test_key)
        for offset in range(1, len(selectable_groups) + 1):
            candidate = selectable_groups[(start_index + offset) % len(selectable_groups)]
            if _normalize_group(candidate) != test_key:
                return candidate
    return candidate_groups[0]


def _build_group_holdout_split(items: list[dict], split_config: dict, seed: int, stratify: bool) -> SplitInfo:
    group_by = str(split_config["group_by"])
    group_label = str(split_config.get("group_label", group_by))
    test_group = split_config["test_group"]
    val_groups = split_config.get("val_groups")
    validation_strategy = str(split_config.get("validation_strategy", "nested_group"))

    test_indices = _filter_indices_by_group(items, group_by, [test_group])
    candidate_train_indices = [
        idx for idx, item in enumerate(items) if str(item.get(group_by)) != str(test_group)
    ]

    if val_groups:
        validation_strategy = "explicit_group"
        val_indices = _filter_indices_by_group(items, group_by, list(val_groups))
        val_index_set = set(val_indices)
        train_indices = [idx for idx in candidate_train_indices if idx not in val_index_set]
    elif validation_strategy == "nested_group":
        val_group = _choose_nested_val_group(items, split_config, group_by=group_by, test_group=test_group)
        val_groups = [val_group]
        val_indices = _filter_indices_by_group(items, group_by, val_groups)
        val_index_set = set(val_indices)
        train_indices = [idx for idx in candidate_train_indices if idx not in val_index_set]
    elif validation_strategy == "random_stratified":
        val_ratio = float(split_config.get("val_ratio", 0.1))
        labels = [items[idx]["label_id"] for idx in candidate_train_indices]
        split_kwargs = {
            "test_size": val_ratio,
            "random_state": seed,
        }
        if stratify:
            split_kwargs["stratify"] = labels
        try:
            train_indices, val_indices = _train_test_split(candidate_train_indices, **split_kwargs)
        except ValueError:
            split_kwargs.pop("stratify", None)
            train_indices, val_indices = _train_test_split(candidate_train_indices, **split_kwargs)
    else:
        raise ValueError(f"Unsupported group_holdout validation_strategy: {validation_strategy}")

    details = {
        "group_by": group_by,
        "group_label": group_label,
        "test_group": test_group,
        "val_groups": val_groups,
        "val_ratio": split_config.get("val_ratio", 0.1),
        "validation_strategy": validation_strategy,
        "selectable_groups": split_config.get("selectable_groups"),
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


def _build_predefined_split(items: list[dict], split_config: dict) -> SplitInfo:
    split_field = str(split_config.get("split_field", "split"))
    train_value = split_config.get("train_value", "train")
    val_value = split_config.get("val_value", "dev")
    test_value = split_config.get("test_value", "test")

    train_indices = [idx for idx, item in enumerate(items) if str(item.get(split_field)) == str(train_value)]
    val_indices = [idx for idx, item in enumerate(items) if str(item.get(split_field)) == str(val_value)]
    test_indices = [idx for idx, item in enumerate(items) if str(item.get(split_field)) == str(test_value)]
    if not train_indices or not val_indices or not test_indices:
        raise ValueError(
            "Predefined split requires non-empty train, validation, and test partitions. "
            f"Found train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}."
        )

    details = {
        "split_field": split_field,
        "train_value": train_value,
        "val_value": val_value,
        "test_value": test_value,
        "group_label": split_config.get("group_label", "split"),
        "validation_strategy": "official_predefined",
    }
    return SplitInfo(
        train_indices=sorted(train_indices),
        val_indices=sorted(val_indices),
        test_indices=sorted(test_indices),
        split_mode="predefined",
        details=details,
    )


def build_splits(items: list[dict], split_config: dict, seed: int) -> SplitInfo:
    mode = split_config["mode"]
    stratify = bool(split_config.get("stratify", True))

    if mode == "group_lists":
        return _build_group_lists_split(items, split_config)

    if mode == "group_holdout":
        return _build_group_holdout_split(items, split_config, seed=seed, stratify=stratify)

    if mode == "predefined":
        return _build_predefined_split(items, split_config)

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
                "validation_strategy": split_config.get("validation_strategy", "nested_group"),
                "selectable_groups": split_config.get("selectable_groups"),
            },
            seed=seed,
            stratify=stratify,
        )

    raise ValueError(f"Unsupported split mode: {mode}")
