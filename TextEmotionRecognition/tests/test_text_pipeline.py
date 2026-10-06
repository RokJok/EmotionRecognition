import torch
import pytest
from torch.utils.data import DataLoader

from src.data.collate import pad_text_collate
from src.data.dataset import TextEmotionDataset
from src.data.pipeline import build_text_processor
from src.data.tokenization import basic_tokenize, build_vocabulary


def test_basic_tokenizer_and_vocab_encode_unknowns():
    items = [{"text": "Happy, happy day!"}]
    vocab = build_vocabulary(items, {"lowercase": True, "min_freq": 1, "max_vocab_size": 10})
    assert basic_tokenize("Happy, day!", lowercase=True) == ["happy", ",", "day", "!"]
    assert vocab.encode(["happy", "missing"])[0] == vocab.token_to_id["happy"]
    assert vocab.encode(["happy", "missing"])[1] == vocab.unk_id


def test_text_dataset_and_collate_pad_batch():
    items = [{"utterance_id": "a", "text": "I am happy", "label_id": 1}, {"utterance_id": "b", "text": "Sad", "label_id": 0}]
    processor, _ = build_text_processor({"backend": "simple", "lowercase": True, "max_length": 8}, train_items=items)
    batch = next(iter(DataLoader(TextEmotionDataset(items, processor), batch_size=2, collate_fn=pad_text_collate)))
    assert batch["inputs"].shape[0] == 2
    assert batch["attention_mask"].shape == batch["inputs"].shape
    assert torch.equal(batch["labels"], torch.tensor([1, 0]))
    assert batch["metadata"][0]["utterance_id"] == "a"
    assert batch["padding_mask"].dtype == torch.bool


def test_transformer_backend_requires_pretrained_opt_in():
    with pytest.raises(ValueError, match="requires experiment.allow_pretrained"):
        build_text_processor({"backend": "transformer", "pretrained_model_name": "xlnet-base-cased"}, train_items=[])
