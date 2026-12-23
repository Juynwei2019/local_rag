import json
import time
from io import BytesIO

import httpx
import numpy as np
import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient
from onnx import TensorProto as T
from onnx import helper as h
from onnx import save
from streamlit.testing.v1 import AppTest
from tokenizers import Tokenizer, models, pre_tokenizers

from backend.app import main
from backend.app.embedding import BGE


class Encoder:
    token_count = staticmethod(len)
    profile = "test-encoder"
    broken = False

    def __init__(self, directory):
        pass

    def encode(self, texts):
        if self.broken:
            raise RuntimeError
        return [[int("請假" in t), int("請假" not in t)] + [0] * 510 for t in texts]


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_RAG_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(main, "BGE", Encoder)


@pytest.fixture
def client(setup):
    with TestClient(main.app, base_url="http://localhost/api/v1/") as api:
        yield api


def upload(api, name, data, expected="ready"):
    response = api.post("documents", files={"file": (name, data)})
    assert response.status_code == 202, response.text
    did = response.json()["id"]
    for _ in range(200):
        doc = api.get("documents/" + did).json()
        if doc["latest_build"]["state"] in ("failed", "ready"):
            break
        time.sleep(0.05)
    assert doc["latest_build"]["state"] == expected, doc
    return doc


def search(api, query="請假"):
    result = api.post("search", json={"query": query})
    assert result.status_code == 200, result.text
    return result.json()["items"]


def test_formats(client):
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((50, 50), "Policy")
        doc = upload(client, "sample.pdf", pdf.tobytes())
        assert doc["latest_build"]["warnings"] == ["NO_TEXT_PAGE_1"]
    word = Document()
    word.add_paragraph("內文")
    word.add_table(rows=1, cols=1).cell(0, 0).text = "表格內容"
    stream = BytesIO()
    word.save(stream)
    upload(client, "word.docx", stream.getvalue())
    upload(client, "note.md", "# 標題")
    upload(client, "../中文.txt", "\n請假須提前三日")
    items = search(client)
    assert items[0]["name"] == "中文.txt" and items[0]["score"] > 0.99
    assert {(x["location"]["kind"], x["location"]["start"]) for x in items} == {
        ("page", 2),
        ("paragraph", 1),
        ("table_row", 1),
        ("line", 1),
        ("line", 2),
    }
    assert client.get("documents?limit=1").json()["total"] == 4


def test_failure_retry(client):
    encoder = main.app.state.library.encoder
    encoder.broken = True
    assert (
        upload(client, "a.txt", "內容", "failed")["latest_build"]["error_code"]
        == "EMBED_FAILED"
    )
    encoder.broken = False
    assert not search(client)
    upload(client, "a.txt", "內容")
    assert len(search(client)) == 1
    assert (
        client.post("documents", files={"file": ("copy.txt", "內容")}).status_code
        == 200
    )
    assert client.get("documents").json()["total"] == 1


def test_restart(setup):
    def connect():
        return TestClient(main.app, base_url="http://localhost/api/v1/")

    with connect() as api:
        doc = upload(api, "a.md", "請假")
        before = search(api)
    with connect() as api:
        assert search(api) == before
        library = main.app.state.library
        library.update(doc["active_build_id"], "embedding")
        assert not search(api)
    with connect() as api:
        main.app.state.library.worker.submit(lambda: None).result(timeout=10)
        assert search(api)[0]["text"] == "請假"


def test_reject(client):
    for filename, data, code in [
        ("a.exe", "x", 415),
        ("empty.txt", b"", 422),
        ("too.txt", b"x" * (20 * 1024**2 + 1), 413),
    ]:
        assert (
            client.post("documents", files={"file": (filename, data)}).status_code
            == code
        )
    assert (
        upload(client, "bad.pdf", b"wrong", "failed")["latest_build"]["error_code"]
        == "PARSE_FAILED"
    )
    with pymupdf.open() as pdf:
        pdf.new_page()
        assert (
            upload(client, "scan.pdf", pdf.tobytes(), "failed")["latest_build"][
                "error_code"
            ]
            == "NO_TEXT"
        )
    assert client.post("search", json={"query": " "}).status_code == 422
    assert client.get("documents/missing").status_code == 404
    assert not search(client)


def test_onnx_encoder(tmp_path, server, monkeypatch, tiny_qwen):
    tiny_qwen("提前三日。", "[1]")
    root = tmp_path
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "中文": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))
    graph = h.make_graph(
        [h.make_node("Gather", ["weights", "input_ids"], ["out"])],
        "test",
        [h.make_tensor_value_info("input_ids", T.INT64, ["batch", "tokens"])],
        [h.make_tensor_value_info("out", T.FLOAT, ["batch", "tokens", 512])],
        [h.make_tensor("weights", T.FLOAT, [2, 512], [1, 0] * 256 + [0, 2] * 256)],
    )
    save(
        h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 15)]),
        root / "model.onnx",
    )
    encoder = BGE(root)
    a, b = encoder.encode(["中文", "測試 中文"])
    assert (
        len(a) == 512
        and np.allclose(np.linalg.norm([a, b], axis=1), 1)
        and np.dot(a, b) == 0
    )
    with pytest.raises(ValueError, match="CONTEXT_LIMIT"):
        encoder.encode(["中文 " * 513])
    monkeypatch.setenv("LOCAL_RAG_DATA_DIR", str(root / "db"))
    monkeypatch.setenv("LOCAL_RAG_BGE_DIR", str(root))
    with TestClient(main.app, base_url="http://localhost/api/v1/") as cold:
        upload(cold, "手冊.md", "請假須提前三日")
        before = cold.post("chat", json={"question": "請假期限"}).json()
    url = server(main.app)
    monkeypatch.setenv("LOCAL_RAG_API_PORT", str(httpx.URL(url).port))
    with httpx.Client(base_url=url + "/api/v1/", trust_env=False) as api:
        result = api.post("chat", json={"question": "請假期限"}).json()
        assert result == before
        assert result["answer"] == "提前三日。[1]"
        assert result["sources"][0]["text"] == "請假須提前三日"
    ui = AppTest.from_file("../frontend/app.py", default_timeout=12).run()
    ui.radio[0].set_value("文件庫").run()
    assert not ui.exception and not ui.text_input[0].disabled
    ui.text_input[0].set_value("請假")
    next(button for button in ui.button if button.label == "搜尋").click().run()
    assert not ui.exception and any("請假須提前三日" in x.value for x in ui.text)


def test_rag_events_and_failures(setup, server, monkeypatch):
    from backend.app import rag

    class Model:
        def __init__(self, directory):
            self.calls = 0

        def fit(self, question, sources):
            return sources

        async def stream(self, question, sources):
            self.calls += 1
            assert "請假" in sources[0]["text"]
            if "罰款" in question:
                yield rag.INSUFFICIENT
            elif "錯誤" in question:
                yield "回答 [99]"
            elif "中斷" in question:
                yield "未完成"
                raise RuntimeError
            else:
                yield "提前三個工作日"
                yield "。[1]"

    monkeypatch.setattr(main, "Qwen", Model)
    url = server(main.app)
    monkeypatch.setenv("LOCAL_RAG_API_PORT", str(httpx.URL(url).port))
    with httpx.Client(base_url=url + "/api/v1/", trust_env=False) as api:
        payload = {"question": "請假期限"}
        assert api.post("chat", json=payload).json() == rag.insufficient()
        assert main.app.state.llm.calls == 0
        doc = upload(api, "手冊.md", "人事規定\n請假須提前三個工作日")
        result = api.post("chat", json=payload).json()
        assert result["answer"] == "提前三個工作日。[1]"
        (source,) = result["sources"]
        assert source["document_id"] == doc["id"] and source["location"]["start"] == 2
        lines = api.post("chat/stream", json=payload).text.splitlines()
        assert lines[::3] == [
            "event: sources",
            "event: delta",
            "event: delta",
            "event: done",
        ]
        assert len(json.loads(lines[1][6:])["items"]) == 2
        assert json.loads(lines[-2][6:]) == result
        assert (
            api.post("chat", json={"question": "請假罰款？"}).json()
            == rag.insufficient()
        )
        bad = {"question": "請假錯誤"}
        assert api.post("chat", json=bad).status_code == 502
        for q, code in [
            ("請假錯誤", "CITATION_INVALID"),
            ("請假中斷", "MODEL_UNAVAILABLE"),
        ]:
            text = api.post("chat/stream", json={"question": q}).text
            assert code in text and "event: done" not in text
        assert api.post("chat", json={**payload, "top_k": 0}).status_code == 422
    ui = AppTest.from_file("../frontend/app.py", default_timeout=10).run()
    ui.chat_input[0].set_value("請假期限").run()
    assert not ui.exception and len(ui.expander) == 1
    assert "手冊.md" in ui.expander[0].text[0].value
    assert "請假須提前三個工作日" in ui.expander[0].text[1].value
    ui.chat_input[0].set_value("請假錯誤").run()
    assert ui.error and len(ui.session_state["turns"]) == 1
