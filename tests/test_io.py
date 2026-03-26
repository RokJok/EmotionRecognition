import json

import pytest

from src.utils.io import save_json


def test_save_json_preserves_existing_file_when_write_fails(tmp_path, monkeypatch):
    payload_path = tmp_path / "payload.json"
    payload_path.write_text(json.dumps({"status": "old"}), encoding="utf-8")
    original_content = payload_path.read_text(encoding="utf-8")

    def failing_dump(payload, handle, indent=2):
        handle.write('{"status": ')
        raise RuntimeError("disk full")

    monkeypatch.setattr("src.utils.io.json.dump", failing_dump)

    with pytest.raises(RuntimeError):
        save_json({"status": "new"}, payload_path)

    assert payload_path.read_text(encoding="utf-8") == original_content
    assert list(tmp_path.glob("payload.json.tmp-*.json")) == []
