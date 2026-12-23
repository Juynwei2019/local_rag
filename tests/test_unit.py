import json

import pytest
from pydantic import ValidationError

from backend.app.main import Question, event


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "  "},
        {"question": "字" * 1001},
        {"question": "你好", "url": "external"},
    ],
)
def test_reject_invalid_input(payload):
    with pytest.raises(ValidationError):
        Question(**payload)


def test_trim_question():
    assert Question(question=" 你好  ").question == "你好"


def test_sse_escapes_newlines():
    data = {"text": "中文\n\nevent: done"}
    lines = event("delta", data).splitlines()
    assert lines[0] == "event: delta"
    assert json.loads(lines[1][6:]) == data
    assert lines[2:] == [""]


def test_chunks():
    from backend.app.embedding import chunks

    text = "甲" * 200 + "。" + "乙" * 500
    parts = list(chunks([("page", 1, text), ("page", 2, "下一頁")]))
    assert parts[0][1].endswith("。")
    assert all(0 < len(body) <= 350 for _, body in parts)
    assert parts[0][1] + "".join(body[60:] for _, body in parts[1:-1]) == text
    assert parts[-1][0]["start"] == 2


def test_split_on_token_limit():
    from backend.app.embedding import chunks

    parts = list(chunks([("line", 1, "甲" * 350)], lambda text: 2 + len(text) * 2))
    assert all(len(body) * 2 + 2 <= 512 for _, body in parts)
    assert parts[0][1] + "".join(body[60:] for _, body in parts[1:]) == "甲" * 350


def test_qwen_template():
    from backend.app.llm import prompt

    message = prompt("測試")
    assert "繁體中文" in message
    assert "<|im_start|>user\n測試<|im_end|>" in message
    assert message.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
