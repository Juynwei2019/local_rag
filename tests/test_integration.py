import asyncio
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from streamlit.testing.v1 import AppTest

from backend.app import main


@pytest.fixture
def server():
    servers = []

    def start(app):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        runner = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(
            target=runner.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        servers.append((runner, thread))
        for _ in range(200):
            if runner.started:
                return f"http://127.0.0.1:{port}"
            time.sleep(0.01)
        pytest.fail("startup timed out")

    yield start
    for runner, thread in reversed(servers):
        runner.should_exit = True
        thread.join(timeout=3)
        assert not thread.is_alive()


@pytest.fixture
def api(server, monkeypatch):
    mock = FastAPI()
    monkeypatch.setattr(main, "MODEL", "qwen3:4b")

    @mock.get("/api/tags")
    def tags():
        return {"models": [{"name": "qwen3:4b", "size": 10, "digest": "local"}]}

    @mock.post("/api/chat")
    async def chat(body: dict):
        assert body["model"] == "qwen3:4b" and body["think"] is False
        question = body["messages"][-1]["content"]

        async def chunks():
            if question == "逾時":
                await asyncio.sleep(2)
            yield '{"message":{"content":"你"},"done":false}\n'
            if question == "停止":
                await asyncio.sleep(5)
            if question != "中斷":
                yield '{"message":{"content":"好"},"done":true}\n'

        return StreamingResponse(chunks())

    monkeypatch.setattr(main, "OLLAMA", server(mock))
    with httpx.Client(
        base_url=server(main.app) + "/api/v1/", trust_env=False
    ) as client:
        yield client


def test_health(api, monkeypatch):
    assert api.get("health").json()["capabilities"]["chat"]
    assert api.get("models").json()["items"][0]["size_bytes"] == 10
    monkeypatch.setattr(main, "MODEL", "missing")
    assert api.get("health").json()["components"]["model"] == "missing"
    monkeypatch.setattr(main, "OLLAMA", "http://127.0.0.1:0")
    assert api.get("health").json()["components"]["ollama"] == "unavailable"
    assert api.get("models").status_code == 503


def test_validation(api):
    response = api.post("chat/stream", json={"question": " "})
    assert response.status_code == 422
    assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]
    assert (
        api.get("health", headers={"Origin": "https://example.org"}).status_code == 403
    )


def test_stream(api):
    response = api.post("chat/stream", json={"question": "測試"})
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = response.text.splitlines()
    assert lines[::3] == ["event: delta", "event: delta", "event: done"]
    assert json.loads(lines[-2][6:])["answer"] == "你好"


@pytest.mark.parametrize(
    "question,code", [("中斷", "MODEL_UNAVAILABLE"), ("逾時", "GENERATION_TIMEOUT")]
)
def test_incomplete(api, monkeypatch, question, code):
    monkeypatch.setattr(main, "FIRST_TOKEN", 0.3)
    text = api.post("chat/stream", json={"question": question}).text
    assert (
        "event: done" not in text and text.count("event: error") == 1 and code in text
    )
    test_stream(api)


def test_disconnect(api):
    with api.stream("POST", "chat/stream", json={"question": "停止"}) as response:
        lines = response.iter_lines()
        assert next(lines) == "event: delta"
        assert api.post("chat/stream", json={"question": "忙碌"}).status_code == 429
    for _ in range(100):
        if not main.generation.locked():
            break
        time.sleep(0.01)
    assert not main.generation.locked()
    test_stream(api)


def test_frontend(api, monkeypatch):
    monkeypatch.setenv("LOCAL_RAG_API_PORT", str(api.base_url.port))
    ui = AppTest.from_file("../frontend/app.py", default_timeout=8).run()
    assert not ui.exception and not ui.chat_input[0].disabled
    ui.chat_input[0].set_value("測試").run()
    assert not ui.exception and ui.session_state["turns"] == [("測試", "你好")]
    ui.chat_input[0].set_value("中斷").run()
    assert ui.error and ui.session_state["retry"] == "中斷"


def test_frontend_offline(monkeypatch):
    monkeypatch.setenv("LOCAL_RAG_API_PORT", "0")
    ui = AppTest.from_file("../frontend/app.py").run()
    assert ui.chat_input[0].disabled and "FastAPI" in ui.error[0].value


def test_reject_cloud(api, monkeypatch):
    monkeypatch.setattr(main, "MODEL", "qwen3:4b-cloud")
    assert api.post("chat/stream", json={"question": "測試"}).status_code == 503
