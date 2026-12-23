import shutil

import pytest
from onnx import TensorProto as T
from onnx import helper as h
from onnx import save
from tokenizers import Tokenizer, models

import download_models as dm


@pytest.fixture
def destination(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_RAG_LLM_DIR")
    monkeypatch.delenv("LOCAL_RAG_BGE_DIR")
    root = tmp_path / "data"
    monkeypatch.setattr(dm, "DATA", root)
    return root


@pytest.mark.parametrize("size", ["0.6B", "1.7B", "4B"])
def test_selection(destination, monkeypatch, size):
    calls = []
    monkeypatch.setattr(dm, "install", lambda *args: calls.append(args))
    assert dm.main(["--only", "qwen", "--size", size.lower()]) == 0
    assert len(calls) == 1 and size in calls[0][0]
    assert calls[0][1] == destination / ("qwen3" if size == "0.6B" else "qwen3-" + size)


def test_retry(destination, monkeypatch):
    def broken(repo, local_dir, allow_patterns):
        (local_dir / "partial").touch()
        raise OSError

    monkeypatch.setattr(dm, "snapshot_download", broken)
    assert dm.main(["--only", "qwen"]) == 1
    assert not (destination / "qwen3").exists()
    assert (destination / "qwen3.partial/partial").exists()


def test_install_and_skip(destination, tmp_path, monkeypatch, tiny_qwen):
    tiny_qwen("你", "好")
    monkeypatch.delenv("LOCAL_RAG_LLM_DIR")
    calls = []

    def fetch(repo, local_dir, allow_patterns):
        calls.append(repo)
        if "Qwen" in repo:
            shutil.copytree(tmp_path / "qwen3", local_dir, dirs_exist_ok=True)
            return
        Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(
            str(local_dir / "tokenizer.json")
        )
        (local_dir / "onnx").mkdir()
        graph = h.make_graph(
            [h.make_node("Gather", ["weights", "input_ids"], ["out"])],
            "test",
            [h.make_tensor_value_info("input_ids", T.INT64, [1, None])],
            [h.make_tensor_value_info("out", T.FLOAT, [1, None, 512])],
            [h.make_tensor("weights", T.FLOAT, [1, 512], [1] * 512)],
        )
        save(
            h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 15)]),
            local_dir / "onnx/model.onnx",
        )

    monkeypatch.setattr(dm, "snapshot_download", fetch)
    assert dm.main([]) == 0
    assert dm.main([]) == 0
    assert len(calls) == 2
    assert (destination / "bge/model.onnx").exists()
    assert (destination / "qwen3/onnx/model_q4.onnx").exists()
    path = destination / "qwen3/config.json"
    path.write_text("{}")
    assert dm.main([]) == 1
    assert path.read_text() == "{}" and len(calls) == 2
