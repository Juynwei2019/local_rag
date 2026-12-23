import hashlib
from threading import Lock

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class BGE:
    """Local BGE-small-zh-v1.5 ONNX encoder with CLS pooling."""

    def __init__(self, directory):
        ort.disable_telemetry_events()
        model = directory / "model.onnx"
        tokenizer = directory / "tokenizer.json"
        with model.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256")
        digest.update(tokenizer.read_bytes())
        self.profile = "bge-v1-" + digest.hexdigest()
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model), opts, providers=["CPUExecutionProvider"]
        )
        self.lock = Lock()
        self.encode(["測試"])

    def token_count(self, text):
        return len(self.tokenizer.encode(text).ids)

    def encode(self, texts):
        with self.lock:
            tokens = self.tokenizer.encode_batch(texts)
            if len(tokens[0].ids) > 512:
                raise ValueError("CONTEXT_LIMIT")
            fields = {
                "input_ids": "ids",
                "attention_mask": "attention_mask",
                "token_type_ids": "type_ids",
            }
            inputs = {
                i.name: np.asarray(
                    [getattr(t, fields[i.name]) for t in tokens], dtype=np.int64
                )
                for i in self.session.get_inputs()
            }
            states = self.session.run(None, inputs)[0]
            vectors = states[:, 0, :] if states.ndim == 3 else states
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if vectors.shape != (len(texts), 512) or not np.all(
                np.isfinite(norms) & (norms > 0)
            ):
                raise ValueError("INVALID_MODEL")
            return (vectors / norms).tolist()


def chunks(blocks, token_count=len):
    """Stay within the BERT token budget even for byte-heavy mixed text."""
    for kind, number, text in blocks:
        start = 0
        while start < len(text):
            end = min(len(text), start + 350)
            if end < len(text):
                boundary = max(text.rfind(c, start + 175, end) for c in "。！？；\n")
                if boundary >= 0:
                    end = boundary + 1
            while token_count(text[start:end]) > 512:
                if end - start <= 1:
                    raise ValueError("CONTEXT_LIMIT")
                end = start + (end - start) // 2
            part = text[start:end].strip()
            if part:
                yield {"kind": kind, "start": number, "end": number}, part
            if end == len(text):
                break
            start = max(start + 1, end - 60)
