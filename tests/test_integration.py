import asyncio
import json
import time

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from backend.app import main


@pytest.fixture
def api(server, monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_RAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_RAG_BGE_DIR", str(tmp_path))

    class Model:
        def __init__(self, directory):
            self.info = {"name": directory.name, "size_bytes": 10}

        async def stream(self, question, sources=None):
            if question == "逾時":
                await asyncio.sleep(2)
            yield "你"
            if question == "停止":
                await asyncio.sleep(5)
            if question == "中斷":
                raise RuntimeError
            yield "好"

    monkeypatch.setattr(main, "Qwen", Model)
    with httpx.Client(
        base_url=server(main.app) + "/api/v1/", trust_env=False
    ) as client:
        yield client


def test_health(api, monkeypatch):
    assert api.get("health").json()["capabilities"]["direct"]
    assert api.get("models").json()["items"][0]["size_bytes"] == 10
    assert api.get("health").json()["components"]["model"] == "ok"


def test_validation(api):
    response = api.post("chat/stream", json={"mode": "direct", "question": " "})
    assert response.status_code == 422
    assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]
    assert (
        api.get("health", headers={"Origin": "https://example.org"}).status_code == 403
    )


def test_stream(api):
    response = api.post("chat/stream", json={"mode": "direct", "question": "測試"})
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = response.text.splitlines()
    assert lines[::3] == ["event: delta", "event: delta", "event: done"]
    assert json.loads(lines[-2][6:])["answer"] == "你好"


@pytest.mark.parametrize(
    "question,code", [("中斷", "MODEL_UNAVAILABLE"), ("逾時", "GENERATION_TIMEOUT")]
)
def test_incomplete(api, monkeypatch, question, code):
    monkeypatch.setattr(main, "FIRST_TOKEN", 0.3)
    text = api.post("chat/stream", json={"mode": "direct", "question": question}).text
    assert (
        "event: done" not in text and text.count("event: error") == 1 and code in text
    )
    test_stream(api)


def test_disconnect(api):
    with api.stream(
        "POST", "chat/stream", json={"mode": "direct", "question": "停止"}
    ) as response:
        lines = response.iter_lines()
        assert next(lines) == "event: delta"
        assert (
            api.post(
                "chat/stream", json={"mode": "direct", "question": "忙碌"}
            ).status_code
            == 429
        )
    for _ in range(100):
        if not main.generation.locked():
            break
        time.sleep(0.01)
    assert not main.generation.locked()
    test_stream(api)


def test_frontend(api, monkeypatch):
    monkeypatch.setenv("LOCAL_RAG_API_PORT", str(api.base_url.port))
    ui = AppTest.from_file("../frontend/app.py", default_timeout=8).run()
    ui.radio[0].set_value("模型測試").run()
    assert not ui.exception and not ui.chat_input[0].disabled
    ui.chat_input[0].set_value("測試").run()
    assert not ui.exception and ui.session_state["turns"][0][2]["answer"] == "你好"
    ui.chat_input[0].set_value("中斷").run()
    assert ui.error and ui.session_state["retry"] == "中斷"


def test_frontend_offline(monkeypatch):
    monkeypatch.setenv("LOCAL_RAG_API_PORT", "0")
    ui = AppTest.from_file("../frontend/app.py").run()
    assert ui.chat_input[0].disabled and "FastAPI" in ui.error[0].value


@pytest.mark.parametrize("status", ["missing", "unavailable"])
def test_no_model(server, monkeypatch, tmp_path, status):
    monkeypatch.setenv("LOCAL_RAG_LLM_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_RAG_DATA_DIR", str(tmp_path))
    if status == "unavailable":
        (tmp_path / "config.json").write_text("{}")
    with httpx.Client(base_url=server(main.app) + "/api/v1/", trust_env=False) as api:
        assert api.get("models").json() == {"items": []}
        assert api.get("health").json()["components"]["model"] == status
        assert (
            api.post(
                "chat/stream", json={"mode": "direct", "question": "測試"}
            ).status_code
            == 503
        )
        assert api.get("documents").status_code == 200


def test_library_without_model(api, monkeypatch):
    assert api.get("health").json()["components"]["embedding"] == "missing"
    assert api.get("documents").json()["items"] == []
    assert not api.get("health").json()["capabilities"]["chat"]
    for route in ("chat", "chat/stream"):
        result = api.post(route, json={"question": "請假"})
        assert (
            result.status_code == 503
            and result.json()["error"]["code"] == "INDEX_UNAVAILABLE"
        )
    assert api.post("search", json={"query": "查詢"}).status_code == 503
    assert api.post("documents", files={"file": ("note.md", "內容")}).status_code == 503
    monkeypatch.setenv("LOCAL_RAG_API_PORT", str(api.base_url.port))
    ui = AppTest.from_file("../frontend/app.py", default_timeout=8).run()
    ui.radio[0].set_value("文件庫").run()
    assert not ui.exception and any("BGE" in w.value for w in ui.warning)
