import torch
import pytest

from src.models import build_model
from src.utils.pretrained_guard import validate_no_pretrained_config


def _batch():
    inputs = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long)
    lengths = torch.tensor([3, 2], dtype=torch.long)
    attention_mask = (inputs != 0).long()
    padding_mask = inputs == 0
    return inputs, lengths, attention_mask, padding_mask


def test_textcnn_forward_shape():
    inputs, lengths, attention_mask, padding_mask = _batch()
    model = build_model({"name": "textcnn", "embedding_dim": 16, "num_filters": 4, "filter_sizes": [2, 3]}, {"backend": "simple"}, 3, 16, 0)
    assert model(inputs=inputs, lengths=lengths, attention_mask=attention_mask, padding_mask=padding_mask)["logits"].shape == (2, 3)


def test_emonet_bilstm_forward_shape():
    inputs, lengths, attention_mask, padding_mask = _batch()
    model = build_model({"name": "emonet_bilstm", "embedding_dim": 12, "hidden_size": 8, "num_layers": 1, "attention": True}, {"backend": "simple"}, 4, 16, 0)
    assert model(inputs=inputs, lengths=lengths, attention_mask=attention_mask, padding_mask=padding_mask)["logits"].shape == (2, 4)


def test_bigru_mha_forward_shape():
    inputs, lengths, attention_mask, padding_mask = _batch()
    model = build_model(
        {"name": "bigru_mha", "embedding_dim": 12, "hidden_size": 8, "num_layers": 1, "num_heads": 4, "classifier_dropout": 0.1},
        {"backend": "simple"},
        4,
        16,
        0,
    )
    assert model(inputs=inputs, lengths=lengths, attention_mask=attention_mask, padding_mask=padding_mask)["logits"].shape == (2, 4)


def test_from_scratch_guard_rejects_pretrained_text_config():
    with pytest.raises(ValueError, match="Pretrained TER components are disabled"):
        validate_no_pretrained_config(
            {
                "experiment": {"allow_pretrained": False},
                "text": {"backend": "transformer", "pretrained_model_name": "xlnet-base-cased"},
                "model": {"name": "xlnet_bigru_att", "pretrained_model_name": "xlnet-base-cased"},
            }
        )


def test_xlnet_requires_explicit_pretrained_opt_in():
    inputs, lengths, attention_mask, padding_mask = _batch()
    with pytest.raises(ValueError, match="requires experiment.allow_pretrained"):
        build_model(
            {"name": "xlnet_bigru_att", "use_dummy_transformer": True, "dummy_vocab_size": 16, "transformer_hidden_size": 10},
            {"backend": "transformer"},
            5,
            None,
            0,
        )


def test_xlnet_bigru_att_dummy_forward_shape():
    inputs, lengths, attention_mask, padding_mask = _batch()
    model = build_model(
        {
            "name": "xlnet_bigru_att",
            "allow_pretrained": True,
            "use_dummy_transformer": True,
            "dummy_vocab_size": 16,
            "transformer_hidden_size": 10,
            "gru_hidden_size": 6,
            "attention_size": 8,
        },
        {"backend": "transformer"},
        5,
        None,
        0,
    )
    assert model(inputs=inputs, lengths=lengths, attention_mask=attention_mask, padding_mask=padding_mask)["logits"].shape == (2, 5)
