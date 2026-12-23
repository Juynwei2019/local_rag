"""Single-worker local chat and document search."""

import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path

import httpx
from fastapi import FastAPI, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .embedding import BGE
from .library import Library

MODEL = os.getenv("LOCAL_RAG_MODEL", "qwen3:4b")
OLLAMA = "http://127.0.0.1:11434"
FIRST_TOKEN, IDLE = 120, 60


@asynccontextmanager
async def lifespan(app):
    directory = Path(os.getenv("LOCAL_RAG_BGE_DIR", "data/bge"))
    try:
        encoder = BGE(directory)
        app.state.embedding = "ok"
    except FileNotFoundError:
        encoder = None
        app.state.embedding = "missing"
    except Exception:  # noqa: BLE001 - isolate native model and index errors from chat
        encoder = None
        app.state.embedding = "unavailable"
    library = Library(Path(os.getenv("LOCAL_RAG_DATA_DIR", "data")), encoder)
    app.state.library = library
    try:
        yield
    finally:
        library.close()


app = FastAPI(title="Local RAG", version="0.2.0", lifespan=lifespan)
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
    return JSONResponse(error("INVALID_INPUT", "請檢查輸入欄位及長度。", False), 422)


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
        "status": "ok" if installed and app.state.library.encoder else "degraded",
        "model": MODEL,
        "components": {
            "api": "ok",
            "embedding": app.state.embedding,
            "sqlite": "ok",
            "chroma": "ok",
            "ollama": "ok" if items is not None else "unavailable",
            "model": "unknown" if items is None else ("ok" if installed else "missing"),
        },
        "capabilities": {
            "upload": bool(app.state.library.encoder),
            "search": bool(app.state.library.encoder),
            "chat": installed,
        },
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


class Search(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


def unavailable():
    return JSONResponse(
        error("INDEX_UNAVAILABLE", "請確認 BGE 模型與本機索引可用。"), 503
    )


@app.get("/api/v1/documents")
def documents(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    return app.state.library.documents(limit=limit, offset=offset)


@app.get("/api/v1/documents/{did}")
def document(did: str):
    items = app.state.library.documents(did)["items"]
    if not items:
        return JSONResponse(error("NOT_FOUND", "找不到文件。", False), 404)
    return items[0]


@app.post("/api/v1/documents")
def upload(file: UploadFile):
    name = Path((file.filename or "").replace(chr(92), "/")).name
    if Path(name).suffix.lower() not in {".txt", ".md", ".pdf", ".docx"}:
        return JSONResponse(
            error("UNSUPPORTED_TYPE", "僅接受 PDF、DOCX、TXT 或 Markdown。", False), 415
        )
    limit = 20 * 1024**2
    data = file.file.read(limit + 1)
    if not data:
        return JSONResponse(error("INVALID_INPUT", "檔案不可為空。", False), 422)
    if len(data) > limit:
        return JSONResponse(
            error("FILE_TOO_LARGE", "檔案不得超過 20 MiB。", False), 413
        )
    library = app.state.library
    if not library.encoder:
        return unavailable()
    did, created = library.submit(name, data)
    return JSONResponse(document(did), 202 if created else 200)


@app.post("/api/v1/search")
def search(body: Search):
    library = app.state.library
    if not library.encoder:
        return unavailable()
    try:
        return {"items": library.search(body.query, body.top_k)}
    except ValueError:
        return JSONResponse(error("CONTEXT_LIMIT", "請縮短搜尋文字。", False), 422)
    except Exception:  # noqa: BLE001 - isolate native model and index errors from chat
        return unavailable()
