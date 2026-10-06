from __future__ import annotations

from pathlib import Path

from src.data.tokenization import SimpleTextProcessor, TransformerTextProcessor, Vocabulary, build_transformer_tokenizer, build_vocabulary


def text_backend(text_config: dict) -> str:
    return str(text_config.get("backend", "simple")).strip().lower()


def build_text_processor(
    text_config: dict,
    train_items: list[dict] | None = None,
    vocab_path: str | Path | None = None,
    save_vocab_path: str | Path | None = None,
):
    backend = text_backend(text_config)
    if backend == "transformer":
        if not bool(text_config.get("allow_pretrained", False)):
            raise ValueError("text.backend='transformer' requires experiment.allow_pretrained=true.")
        return TransformerTextProcessor(build_transformer_tokenizer(text_config), text_config), None
    if backend != "simple":
        raise ValueError(f"Unsupported text backend: {backend}")
    if vocab_path is not None and Path(vocab_path).exists():
        vocabulary = Vocabulary.load(vocab_path)
    elif train_items is not None:
        vocabulary = build_vocabulary(train_items, text_config)
    else:
        raise ValueError("A saved vocab_path or train_items is required for text.backend='simple'.")
    if save_vocab_path is not None:
        vocabulary.save(save_vocab_path)
    return SimpleTextProcessor(vocabulary, text_config), vocabulary
