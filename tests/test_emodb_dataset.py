import numpy as np
import soundfile as sf

from src.data.emodb_dataset import build_emodb_manifest


def test_build_emodb_manifest_parses_filename_metadata(tmp_path):
    audio_path = tmp_path / "03a01Fa.wav"
    sf.write(str(audio_path), np.zeros(1600, dtype=np.float32), 16000)

    manifest = build_emodb_manifest(
        {
            "root": str(tmp_path),
            "classes": ["anger", "boredom", "disgust", "fear", "happiness", "sadness", "neutral"],
            "label_mapping": {
                "W": "anger",
                "L": "boredom",
                "E": "disgust",
                "A": "fear",
                "F": "happiness",
                "T": "sadness",
                "N": "neutral",
            },
        }
    )

    assert len(manifest) == 1
    item = manifest[0]
    assert item["utterance_id"] == "03a01Fa"
    assert item["speaker"] == "03"
    assert item["text_code"] == "a01"
    assert item["raw_label"] == "F"
    assert item["label_name"] == "happiness"
    assert item["duration"] > 0.0
    assert item["speaker_gender"] == "male"
    assert item["speaker_age"] == 31
