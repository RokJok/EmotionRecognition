from __future__ import annotations

from src.models.cnn_bilstm_attention import CNNBiLSTMAttention
from src.models.cnn_lstm import CNNLSTM
from src.models.cnn_transformer import CNNTransformer


def build_model(config: dict, input_features: int, num_classes: int):
    model_name = config["name"]
    if model_name == "cnn_lstm":
        return CNNLSTM(config=config, input_features=input_features, num_classes=num_classes)
    if model_name == "cnn_bilstm_attention":
        return CNNBiLSTMAttention(config=config, input_features=input_features, num_classes=num_classes)
    if model_name == "cnn_transformer":
        return CNNTransformer(config=config, input_features=input_features, num_classes=num_classes)
    raise ValueError(f"Unknown model name: {model_name}")
