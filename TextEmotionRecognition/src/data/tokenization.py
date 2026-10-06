from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path


TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\w\s]", re.UNICODE)


def basic_tokenize(text: str, lowercase: bool = True) -> list[str]:
    if lowercase:
        text = text.lower()
    return TOKEN_RE.findall(text)


class Vocabulary:
    def __init__(self, token_to_id: dict[str, int], pad_token: str = "<pad>", unk_token: str = "<unk>"):
        self.token_to_id = dict(token_to_id)
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.pad_id = self.token_to_id[pad_token]
        self.unk_id = self.token_to_id[unk_token]

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.token_to_id.get(token, self.unk_id) for token in tokens]

    def to_dict(self) -> dict:
        return {"token_to_id": self.token_to_id, "pad_token": self.pad_token, "unk_token": self.unk_token}

    @classmethod
    def from_dict(cls, payload: dict) -> "Vocabulary":
        return cls(
            token_to_id={str(token): int(idx) for token, idx in payload["token_to_id"].items()},
            pad_token=payload.get("pad_token", "<pad>"),
            unk_token=payload.get("unk_token", "<unk>"),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def build_vocabulary(items: list[dict], text_config: dict) -> Vocabulary:
    lowercase = bool(text_config.get("lowercase", True))
    min_freq = int(text_config.get("min_freq", 1))
    max_vocab_size = int(text_config.get("max_vocab_size", 30000))
    pad_token = str(text_config.get("pad_token", "<pad>"))
    unk_token = str(text_config.get("unk_token", "<unk>"))
    counter: Counter[str] = Counter()
    for item in items:
        counter.update(basic_tokenize(str(item.get("text", "")), lowercase=lowercase))
    token_to_id = {pad_token: 0, unk_token: 1}
    for token, count in counter.most_common():
        if count < min_freq or token in token_to_id:
            continue
        if len(token_to_id) >= max_vocab_size:
            break
        token_to_id[token] = len(token_to_id)
    return Vocabulary(token_to_id=token_to_id, pad_token=pad_token, unk_token=unk_token)


class SimpleTextProcessor:
    def __init__(self, vocabulary: Vocabulary, text_config: dict):
        self.vocabulary = vocabulary
        self.lowercase = bool(text_config.get("lowercase", True))
        self.max_length = int(text_config.get("max_length", 128))
        self.pad_id = vocabulary.pad_id

    def encode(self, text: str) -> dict:
        tokens = basic_tokenize(text, lowercase=self.lowercase)
        token_ids = self.vocabulary.encode(tokens[: self.max_length])
        if not token_ids:
            token_ids = [self.vocabulary.unk_id]
        return {"input_ids": token_ids, "attention_mask": [1] * len(token_ids), "length": len(token_ids)}


class TransformerTextProcessor:
    def __init__(self, tokenizer, text_config: dict):
        self.tokenizer = tokenizer
        self.max_length = int(text_config.get("max_length", 128))
        self.pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    def encode(self, text: str) -> dict:
        encoded = self.tokenizer(text, truncation=True, max_length=self.max_length, padding=False, return_attention_mask=True)
        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded.get("attention_mask", [1] * len(input_ids)))
        return {"input_ids": input_ids, "attention_mask": attention_mask, "length": max(1, int(sum(attention_mask)))}


def build_transformer_tokenizer(text_config: dict):
    if not bool(text_config.get("allow_pretrained", False)):
        raise ValueError("build_transformer_tokenizer requires experiment.allow_pretrained=true.")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install transformers to use text.backend='transformer'.") from exc
    tokenizer = AutoTokenizer.from_pretrained(text_config.get("pretrained_model_name", "xlnet-base-cased"))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    return tokenizer
