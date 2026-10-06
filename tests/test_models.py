import pytest

from src.models import validate_model_config, validate_model_overrides


def test_bilstm_attention_rejects_transformer_only_model_keys():
    with pytest.raises(ValueError, match=r"model\.(ff_dim|projection_dim)"):
        validate_model_overrides(
            "cnn_bilstm_attention",
            {
                "model.projection_dim": 192,
                "model.ff_dim": 384,
            },
        )


def test_model_config_rejects_unknown_keys_before_construction():
    with pytest.raises(ValueError, match="Unrecognized model config key"):
        validate_model_config(
            {
                "name": "cnn_bilstm_attention",
                "hidden_size": 128,
                "projection_dim": 192,
            }
        )
