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
