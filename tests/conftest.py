import json
import socket
import threading
import time

import pytest
import uvicorn
from onnx import TensorProto as T
from onnx import helper as h
from onnx import save
from tokenizers import Tokenizer, decoders, models, pre_tokenizers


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


@pytest.fixture
def tiny_qwen(tmp_path, monkeypatch):
    def create(first, second):
        model = tmp_path / "qwen3"
        (model / "onnx").mkdir(parents=True)
        config = {
            "model_type": "qwen3",
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "head_dim": 1,
        }
        (model / "config.json").write_text(json.dumps(config))
        vocab = ["[UNK]", first, second, "<|im_end|>", "<|endoftext|>"]
        tok = Tokenizer(
            models.WordLevel(
                {word: i for i, word in enumerate(vocab)}, unk_token="[UNK]"
            )
        )
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.decoder = decoders.Fuse()
        tok.save(str(model / "tokenizer.json"))

        # Cache length selects two tokens, then EOS. Each invocation appends a cache entry.
        inputs = [
            h.make_tensor_value_info(name, T.INT64, [1, None])
            for name in ("input_ids", "attention_mask", "position_ids")
        ]
        outputs = [h.make_tensor_value_info("logits", T.FLOAT, [1, 1, 5])]
        nodes = [
            h.make_node("Shape", ["past_key_values.0.key"], ["shape"]),
            h.make_node("Gather", ["shape", "axis"], ["step"]),
            h.make_node("Gather", ["scores", "step"], ["logits"]),
        ]
        for kind in ("key", "value"):
            past = f"past_key_values.0.{kind}"
            present = f"present.0.{kind}"
            inputs.append(h.make_tensor_value_info(past, T.FLOAT, [1, 1, None, 1]))
            outputs.append(h.make_tensor_value_info(present, T.FLOAT, [1, 1, None, 1]))
            nodes.append(h.make_node("Concat", [past, "extra"], [present], axis=2))
        graph = h.make_graph(
            nodes,
            "test",
            inputs,
            outputs,
            [
                h.make_tensor("axis", T.INT64, [], [2]),
                h.make_tensor("extra", T.FLOAT, [1, 1, 1, 1], [0]),
                h.make_tensor(
                    "scores",
                    T.FLOAT,
                    [3, 1, 1, 5],
                    [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                ),
            ],
        )
        save(
            h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 15)]),
            model / "onnx/model_q4.onnx",
        )
        monkeypatch.setenv("LOCAL_RAG_LLM_DIR", str(model))

    return create
