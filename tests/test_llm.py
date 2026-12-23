"""Exercise the actual local ONNX/decoder/API path without downloading weights."""

import json

import httpx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import save
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from backend.app import main


def test_local_decoder(tmp_path, monkeypatch, server):
    model = tmp_path / "qwen3"
    (model / "onnx").mkdir(parents=True)
    config = {
        "model_type": "qwen3",
        "num_hidden_layers": 1,
        "num_key_value_heads": 1,
        "head_dim": 1,
    }
    (model / "config.json").write_text(json.dumps(config))
    vocab = ["[UNK]", "你", "好", "<|im_end|>", "<|endoftext|>"]
    tok = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.Fuse()
    tok.save(str(model / "tokenizer.json"))

    # Cache length selects 你, 好, then EOS. Each invocation appends a cache entry.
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
    monkeypatch.setenv("LOCAL_RAG_DATA_DIR", str(tmp_path))
    with httpx.Client(base_url=server(main.app) + "/api/v1/", trust_env=False) as api:
        assert api.get("health").json()["capabilities"]["chat"]
        for question in ("第一次", "第二次"):
            result = api.post("chat/stream", json={"question": question})
            assert "event: done" in result.text and "你好" in result.text, result.text
