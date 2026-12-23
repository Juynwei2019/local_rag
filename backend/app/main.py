"""Single-worker local model diagnostics. Document retrieval arrives in M2/M3."""

import asyncio
import json
import os
import uuid
from contextvars import ContextVar

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

MODEL = os.getenv("LOCAL_RAG_MODEL", "qwen3:4b")
OLLAMA = "http://127.0.0.1:11434"
FIRST_TOKEN, IDLE = 120, 60
app = FastAPI(title="Local RAG", version="0.1.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
generation = asyncio.Lock()


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


def error(code, message, retryable=True):
    return {
        "error": {
            "code": code,
            "message": message,
            "retryable": retryable,
            "request_id": request_id.get(),
        }
    }


request_id = ContextVar("request_id", default="")


@app.middleware("http")
async def local_request(request: Request, call_next):
    request_id.set(str(uuid.uuid4()))
    # Streamlit calls the API server-side. No browser origin is needed.
    if "origin" in request.headers:
        response = JSONResponse(error("FORBIDDEN", "請透過本機介面操作。", False), 403)
    else:
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id.get()
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse(
        error("INVALID_INPUT", "請輸入 1 至 1000 字的問題。", False), 422
    )


def cloud_model():
    return MODEL.endswith("-cloud") or ":cloud" in MODEL


async def models():
    try:
        async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
            result = await client.get(f"{OLLAMA}/api/tags")
            tags = result.raise_for_status().json()["models"]
            return [
                {"name": m["name"], "digest": m["digest"], "size_bytes": m["size"]}
                for m in tags
            ]
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return None


@app.get("/api/v1/models")
async def list_models():
    items = await models()
    if items is None:
        return JSONResponse(error("MODEL_UNAVAILABLE", "請確認 Ollama 已啟動。"), 503)
    return {"items": items}


@app.get("/api/v1/health")
async def health():
    items = await models()
    installed = not cloud_model() and any(m["name"] == MODEL for m in items or [])
    return {
        "status": "ok" if installed else "degraded",
        "model": MODEL,
        "components": {
            "api": "ok",
            "ollama": "ok" if items is not None else "unavailable",
            "model": "unknown" if items is None else ("ok" if installed else "missing"),
        },
        "capabilities": {"upload": False, "search": False, "chat": installed},
    }


def event(name, payload):
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def generate(question):
    payload = {
        "model": MODEL,
        "stream": True,
        "think": False,
        "messages": [
            {"role": "system", "content": "請使用繁體中文回答。"},
            {"role": "user", "content": question},
        ],
        "options": {"num_ctx": 4096, "num_predict": 768, "temperature": 0.1},
    }
    parts = []
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=FIRST_TOKEN) as client:
            async with asyncio.timeout(FIRST_TOKEN) as deadline:
                async with client.stream(
                    "POST", f"{OLLAMA}/api/chat", json=payload
                ) as res:
                    res.raise_for_status()
                    async for line in res.aiter_lines():
                        if not line:
                            continue
                        row = json.loads(line)
                        if not isinstance(row, dict) or "error" in row:
                            break
                        text = row["message"]["content"]
                        if not isinstance(text, str):
                            break
                        if text:
                            deadline.reschedule(
                                asyncio.get_running_loop().time() + IDLE
                            )
                            parts.append(text)
                            yield event("delta", {"text": text})
                        if row.get("done") is True:
                            if parts and row.get("done_reason") != "length":
                                yield event(
                                    "done",
                                    {
                                        "status": "answered",
                                        "answer": "".join(parts),
                                        "sources": [],
                                    },
                                )
                                return
                            break
    except (TimeoutError, httpx.TimeoutException):
        yield event("error", error("GENERATION_TIMEOUT", "生成逾時，請重試。"))
        return
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        pass
    yield event("error", error("MODEL_UNAVAILABLE", "生成中斷，請檢查 Ollama 與模型。"))


class ChatStream(StreamingResponse):
    async def __call__(self, scope, receive, send):
        # Keep the slot until the stream finishes, including client disconnects.
        if generation.locked():
            busy = JSONResponse(
                error("BUSY", "模型忙碌中，請稍後再試。"),
                429,
                headers={"Retry-After": "2"},
            )
            return await busy(scope, receive, send)
        async with generation:
            await super().__call__(scope, receive, send)


@app.post("/api/v1/chat/stream")
async def chat(body: Question):
    if cloud_model():
        return JSONResponse(error("MODEL_UNAVAILABLE", "請使用本地模型。", False), 503)
    return ChatStream(
        generate(body.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store"},
    )
