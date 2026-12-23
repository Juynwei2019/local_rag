import socket
import threading
import time

import pytest
import uvicorn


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


@pytest.fixture(autouse=True)
def isolate_models(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_RAG_LLM_DIR", str(tmp_path / "missing-llm"))
    monkeypatch.setenv("LOCAL_RAG_BGE_DIR", str(tmp_path / "missing-bge"))
