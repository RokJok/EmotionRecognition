from __future__ import annotations

from src.models.bigru_mha import BiGRUMultiHeadAttention
from src.models.emonet_bilstm import EmoNetBiLSTM
from src.models.textcnn import TextCNN
from src.models.xlnet_bigru_att import XLNetBiGRUAttention


def build_model(config: dict, text_config: dict, num_classes: int, vocab_size: int | None = None, pad_token_id: int = 0):
    model_name = config["name"]
    if model_name == "textcnn":
        if vocab_size is None:
            raise ValueError("textcnn requires vocab_size.")
        return TextCNN(config=config, vocab_size=vocab_size, num_classes=num_classes, pad_token_id=pad_token_id)
    if model_name == "emonet_bilstm":
        if vocab_size is None:
            raise ValueError("emonet_bilstm requires vocab_size.")
        return EmoNetBiLSTM(config=config, vocab_size=vocab_size, num_classes=num_classes, pad_token_id=pad_token_id)
    if model_name == "bigru_mha":
        if vocab_size is None:
            raise ValueError("bigru_mha requires vocab_size.")
        return BiGRUMultiHeadAttention(config=config, vocab_size=vocab_size, num_classes=num_classes, pad_token_id=pad_token_id)
    if model_name == "xlnet_bigru_att":
        if not bool(config.get("allow_pretrained", False) or text_config.get("allow_pretrained", False)):
            raise ValueError("xlnet_bigru_att is pretrained-backed and requires experiment.allow_pretrained=true.")
        return XLNetBiGRUAttention(config={**text_config, **config}, num_classes=num_classes, pad_token_id=pad_token_id)
    raise ValueError(f"Unknown model name: {model_name}")
