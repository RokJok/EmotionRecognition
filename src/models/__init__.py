from __future__ import annotations

from src.models.cnn_bilstm_attention import CNNBiLSTMAttention
from src.models.cnn_lstm import CNNLSTM
from src.models.cnn_transformer import CNNTransformer


MODEL_CONFIG_KEYS = {
    "cnn_lstm": frozenset(
        {
            "name",
            "conv_channels",
            "kernel_size",
            "pool_kernel",
            "conv_dropout",
            "hidden_size",
            "num_layers",
            "lstm_dropout",
            "classifier_dropout",
        }
    ),
    "cnn_bilstm_attention": frozenset(
        {
            "name",
            "conv_channels",
            "kernel_size",
            "pool_kernel",
            "conv_dropout",
            "hidden_size",
            "num_layers",
            "lstm_dropout",
            "attention_size",
            "classifier_dropout",
        }
    ),
    "cnn_transformer": frozenset(
        {
            "name",
            "conv_channels",
            "kernel_size",
            "pool_kernel",
            "conv_dropout",
            "projection_dim",
            "num_heads",
            "num_layers",
            "ff_dim",
            "transformer_dropout",
            "classifier_dropout",
        }
    ),
}


def validate_model_config(config: dict) -> None:
    model_name = config.get("name")
    if model_name not in MODEL_CONFIG_KEYS:
        raise ValueError(f"Unknown model name: {model_name}")

    unknown_keys = sorted(set(config) - MODEL_CONFIG_KEYS[model_name])
    if unknown_keys:
        allowed_keys = ", ".join(sorted(MODEL_CONFIG_KEYS[model_name]))
        raise ValueError(
            f"Unrecognized model config key(s) for {model_name}: {', '.join(unknown_keys)}. "
            f"Allowed keys: {allowed_keys}"
        )


def validate_model_overrides(model_name: str, overrides: dict) -> None:
    if model_name not in MODEL_CONFIG_KEYS:
        raise ValueError(f"Unknown model name: {model_name}")

    model_keys = {
        dotted_key.split(".", 1)[1]
        for dotted_key in overrides
        if dotted_key.startswith("model.")
    }
    unknown_keys = sorted(model_keys - MODEL_CONFIG_KEYS[model_name])
    if unknown_keys:
        raise ValueError(
            f"Unrecognized model override key(s) for {model_name}: "
            f"{', '.join(f'model.{key}' for key in unknown_keys)}"
        )


def build_model(config: dict, input_features: int, num_classes: int):
    validate_model_config(config)
    model_name = config["name"]
    if model_name == "cnn_lstm":
        return CNNLSTM(config=config, input_features=input_features, num_classes=num_classes)
    if model_name == "cnn_bilstm_attention":
        return CNNBiLSTMAttention(config=config, input_features=input_features, num_classes=num_classes)
    if model_name == "cnn_transformer":
        return CNNTransformer(config=config, input_features=input_features, num_classes=num_classes)
    raise AssertionError(f"Validated model name has no constructor: {model_name}")
