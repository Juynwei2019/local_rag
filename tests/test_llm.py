"""Exercise the actual local ONNX/decoder/API path without downloading weights."""

import httpx

from backend.app import main


def test_local_decoder(tmp_path, monkeypatch, server, tiny_qwen):
    tiny_qwen("你", "好")
    monkeypatch.setenv("LOCAL_RAG_DATA_DIR", str(tmp_path))
    with httpx.Client(base_url=server(main.app) + "/api/v1/", trust_env=False) as api:
        assert api.get("health").json()["capabilities"]["direct"]
        for question in ("第一次", "第二次"):
            result = api.post(
                "chat/stream", json={"mode": "direct", "question": question}
            )
            assert "event: done" in result.text and "你好" in result.text, result.text
