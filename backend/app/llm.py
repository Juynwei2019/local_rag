"""Local Qwen3 ONNX decoder. Only the model session is shared between requests."""

import asyncio
import json

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from . import rag


def prompt(question, sources=None):
    system = "請使用繁體中文回答。"
    if sources is not None:
        system = rag.SYSTEM
        question = rag.user_message(question, sources)
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


class Qwen:
    def __init__(self, directory):
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config["model_type"] != "qwen3":
            raise ValueError("Expected Qwen3")
        path = directory / "onnx/model_q4.onnx"
        if not path.is_file() or not (directory / "tokenizer.json").is_file():
            raise FileNotFoundError
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.stop = {
            self.tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")
        }
        if None in self.stop:
            raise ValueError("Invalid Qwen tokenizer")
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        inputs = {i.name: i for i in self.session.get_inputs()}
        self.cache = {}
        for layer in range(config["num_hidden_layers"]):
            for kind in ("key", "value"):
                name = f"past_key_values.{layer}.{kind}"
                dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}[
                    inputs[name].type
                ]
                self.cache[name] = np.empty(
                    (1, config["num_key_value_heads"], 0, config["head_dim"]),
                    dtype=dtype,
                )
        self.outputs = [
            "logits",
            *(key.replace("past_key_values.", "present.") for key in self.cache),
        ]
        if set(inputs) != {
            "input_ids",
            "attention_mask",
            "position_ids",
            *self.cache,
        } or not set(self.outputs).issubset(o.name for o in self.session.get_outputs()):
            raise ValueError("Unsupported ONNX decoder interface")
        self.info = {
            "name": directory.name,
            "size_bytes": sum(
                f.stat().st_size
                for f in path.parent.glob(path.name + "*")
                if f.is_file()
            ),
        }

    def tokens(self, question, sources):
        return self.tokenizer.encode(
            prompt(question, sources), add_special_tokens=False
        ).ids

    def fit(self, question, sources):
        while sources and len(self.tokens(question, sources)) > 3200:
            sources = sources[:-1]
        if not sources:
            raise ValueError("CONTEXT_LIMIT")
        return sources

    async def stream(self, question, sources=None):
        ids = self.tokens(question, sources)
        if len(ids) > 3200:
            raise ValueError("CONTEXT_LIMIT")
        decoder = DecodeStream(skip_special_tokens=True)
        cache = self.cache
        length = 0
        options = ort.RunOptions()
        try:
            for _ in range(768):
                end = length + len(ids)
                inputs = {
                    "input_ids": np.array([ids], dtype=np.int64),
                    "position_ids": np.arange(length, end, dtype=np.int64)[None, :],
                    "attention_mask": np.ones((1, end), dtype=np.int64),
                    **cache,
                }
                logits, *present = await asyncio.to_thread(
                    self.session.run, self.outputs, inputs, options
                )
                token = int(logits[0, -1].argmax())
                del logits
                if token in self.stop:
                    return
                cache = dict(zip(self.cache, present, strict=True))
                length = end
                ids = [token]
                text = decoder.step(self.tokenizer, token)
                if text:
                    yield text
            raise RuntimeError("Output limit reached")
        finally:
            options.terminate = True
