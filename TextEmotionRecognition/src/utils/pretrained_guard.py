from __future__ import annotations


PRETRAINED_MODEL_NAMES = {"xlnet_bigru_att"}
PRETRAINED_BACKENDS = {"transformer"}
PRETRAINED_KEY_FRAGMENTS = (
    "pretrained_model_name",
    "pretrained_embedding",
    "pretrained_embeddings",
    "embedding_path",
    "embeddings_path",
)


def pretrained_allowed(config: dict) -> bool:
    return bool(config.get("experiment", {}).get("allow_pretrained", False))


def _walk_config(payload, prefix: str = ""):
    if isinstance(payload, dict):
        for key, value in payload.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path, key, value
            yield from _walk_config(value, path)
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            yield from _walk_config(value, f"{prefix}[{index}]")


def _configured(value) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def validate_no_pretrained_config(config: dict) -> None:
    if pretrained_allowed(config):
        return

    errors: list[str] = []
    text_backend = str(config.get("text", {}).get("backend", "simple")).strip().lower()
    model_name = str(config.get("model", {}).get("name", "")).strip().lower()
    if text_backend in PRETRAINED_BACKENDS:
        errors.append("text.backend='transformer' requires experiment.allow_pretrained=true.")
    if model_name in PRETRAINED_MODEL_NAMES:
        errors.append(f"model.name='{model_name}' requires experiment.allow_pretrained=true.")

    for path, key, value in _walk_config(config):
        key_lower = str(key).lower()
        if any(fragment in key_lower for fragment in PRETRAINED_KEY_FRAGMENTS):
            if _configured(value):
                errors.append(f"{path}={value!r} looks like a pretrained resource.")
        if key_lower in {"use_pretrained", "use_pretrained_embeddings"} and bool(value):
            errors.append(f"{path}=true requires experiment.allow_pretrained=true.")

    if errors:
        detail = " ".join(errors)
        raise ValueError(f"Pretrained TER components are disabled by default. {detail}")


def propagate_pretrained_opt_in(config: dict) -> None:
    if not pretrained_allowed(config):
        return
    config.setdefault("text", {})["allow_pretrained"] = True
    config.setdefault("model", {})["allow_pretrained"] = True
