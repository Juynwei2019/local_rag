"""Single-worker local chat and document search."""

import asyncio
import json
import logging
import os
import uuid
from contextlib import aclosing, asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import rag
from .embedding import BGE
from .library import Library
from .llm import Qwen

FIRST_TOKEN, IDLE = 120, 60


@asynccontextmanager
async def lifespan(app):
    llm_dir = Path(os.getenv("LOCAL_RAG_LLM_DIR", "data/qwen3"))
    app.state.llm = None
    app.state.model_name = llm_dir.name
    try:
        app.state.llm = Qwen(llm_dir)
        app.state.model_status = "ok"
    except FileNotFoundError:
        app.state.model_status = "missing"
    except Exception:  # noqa: BLE001 - keep document search available on invalid weights
        app.state.model_status = "unavailable"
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
    mode: Literal["rag", "direct"] = "rag"
    top_k: int = Field(default=5, ge=1, le=10)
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


@app.get("/api/v1/models")
async def list_models():
    model = app.state.llm
    return {"items": [model.info] if model else []}


@app.get("/api/v1/health")
async def health():
    installed = app.state.llm is not None
    return {
        "status": "ok" if installed and app.state.library.encoder else "degraded",
        "model": app.state.model_name,
        "components": {
            "api": "ok",
            "embedding": app.state.embedding,
            "sqlite": "ok",
            "chroma": "ok",
            "model": app.state.model_status,
        },
        "capabilities": {
            "upload": bool(app.state.library.encoder),
            "search": bool(app.state.library.encoder),
            "chat": installed and bool(app.state.library.encoder),
            "direct": installed,
        },
    }


def event(name, payload):
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def generate(body):
    parts = []
    sources = None
    retrieving = body.mode == "rag"
    try:
        if retrieving:
            items = await asyncio.to_thread(
                app.state.library.search, body.question, body.top_k
            )
            if not items:
                yield "done", rag.insufficient()
                return
            retrieving = False
            sources = app.state.llm.fit(body.question, items)
            yield "sources", {"items": sources}
        async with (
            asyncio.timeout(FIRST_TOKEN) as deadline,
            aclosing(app.state.llm.stream(body.question, sources)) as stream,
        ):
            async for text in stream:
                deadline.reschedule(asyncio.get_running_loop().time() + IDLE)
                parts.append(text)
                yield "delta", {"text": text}
        if parts:
            answer = "".join(parts)
            if sources is None:
                yield "done", {"status": "answered", "answer": answer, "sources": []}
            else:
                yield "done", rag.resolve(answer, sources)
            return
    except TimeoutError:
        yield "error", error("GENERATION_TIMEOUT", "生成逾時，請重試。")
        return
    except ValueError as exc:
        if str(exc) == "CONTEXT_LIMIT":
            yield "error", error("CONTEXT_LIMIT", "請縮短問題。", False)
            return
        if str(exc) == "CITATION_INVALID":
            yield (
                "error",
                error(
                    "CITATION_INVALID",
                    "引用編號無效或缺少來源，已捨棄回答。請重新提問。",
                ),
            )
            return
    except Exception as exc:  # noqa: BLE001 - keep native error details private
        logging.getLogger(__name__).warning("Chat failed: %s", type(exc).__name__)
    if retrieving:
        yield "error", error("INDEX_UNAVAILABLE", "文件檢索失敗，請檢查索引。")
    else:
        yield (
            "error",
            error("MODEL_UNAVAILABLE", "生成中斷，請檢查本機模型或縮短問題。"),
        )


async def events(body):
    async with aclosing(generate(body)) as results:
        async for kind, data in results:
            yield event(kind, data)


def busy():
    return JSONResponse(
        error("BUSY", "模型忙碌中，請稍後再試。"), 429, headers={"Retry-After": "2"}
    )


class ChatStream(StreamingResponse):
    async def __call__(self, scope, receive, send):
        # Keep the slot until the stream finishes, including client disconnects.
        if generation.locked():
            return await busy()(scope, receive, send)
        async with generation:
            await super().__call__(scope, receive, send)


def check_chat(body):
    if app.state.llm is None:
        return JSONResponse(
            error(
                "MODEL_UNAVAILABLE", "請確認本機 Qwen3 模型檔案並重新啟動後端。", False
            ),
            503,
        )
    if body.mode == "rag" and not app.state.library.encoder:
        return unavailable()


@app.post("/api/v1/chat")
async def chat(body: Question):
    if issue := check_chat(body):
        return issue
    if generation.locked():
        return busy()
    async with generation, aclosing(generate(body)) as results:
        async for kind, data in results:
            if kind == "done":
                return data
            if kind == "error":
                status = {
                    "GENERATION_TIMEOUT": 504,
                    "CITATION_INVALID": 502,
                    "CONTEXT_LIMIT": 422,
                }
                return JSONResponse(data, status.get(data["error"]["code"], 503))


@app.post("/api/v1/chat/stream")
async def chat_stream(body: Question):
    if issue := check_chat(body):
        return issue
    return ChatStream(
        events(body),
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
