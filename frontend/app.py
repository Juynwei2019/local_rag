import asyncio
import json
import os

import httpx
import streamlit as st

PORT = int(os.getenv("LOCAL_RAG_API_PORT", "8000"))
API = f"http://127.0.0.1:{PORT}/api/v1"


async def answer(question, output):
    partial = ""
    async with (
        httpx.AsyncClient(timeout=130, trust_env=False) as client,
        client.stream(
            "POST", API + "/chat/stream", json={"question": question, "mode": mode}
        ) as res,
    ):
        if res.status_code != 200:
            await res.aread()
            raise ValueError(res.json()["error"]["message"])
        kind = ""
        async for line in res.aiter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if kind == "delta":
                    partial += data["text"]
                    output.text(
                        ("引用核對前的草稿\n" if mode == "rag" else "") + partial + "▌"
                    )
                elif kind == "done":
                    return data
                elif kind == "error":
                    raise ValueError(data["error"]["message"])
    raise ValueError("連線中斷，請重試。")


async def run_chat(question, output):
    task = asyncio.create_task(answer(question, output))
    try:
        while not task.done():
            await asyncio.wait([task], timeout=0.2)
            # Yield to Streamlit rerun requests even while waiting for the first token.
            if not st.session_state.pending:
                return None
        return task.result()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def stop():
    st.session_state.pending = None


st.set_page_config(page_title="本機問答 · Local RAG", page_icon="📖")
state = st.session_state
state.setdefault("turns", [])
state.setdefault("pending", None)
state.setdefault("retry", None)
state.setdefault("retry_mode", None)
busy = bool(state.pending)

with st.sidebar:
    st.title("Local RAG")
    st.button("重新檢查連線", disabled=busy)
    health = None
    page = st.radio("功能", ["文件問答", "文件庫", "模型測試"], disabled=busy)
    mode = "direct" if page == "模型測試" else "rag"
    ready = False
    try:
        health = (
            httpx.get(API + "/health", timeout=5, trust_env=False)
            .raise_for_status()
            .json()
        )
        ready = health["capabilities"]["direct"]
        st.caption("目前模型")
        st.text(health["model"])
        if ready:
            st.success("本機模型已載入")
        elif health["components"]["model"] == "missing":
            st.warning("缺少 Qwen3 檔案，請依 README 準備模型後重啟後端。")
        else:
            st.warning("模型載入失敗，請檢查 ONNX 格式、分詞器與可用記憶體。")
    except (httpx.HTTPError, ValueError, KeyError):
        st.error("無法連線至後端，請啟動 FastAPI。")
        st.code("uv run uvicorn backend.app.main:app")
    if page == "文件問答" and health and not health["capabilities"]["search"]:
        st.warning("文件問答需要 BGE，請到文件庫查看設定。")
        ready = False
    if st.button("清除對話", disabled=busy):
        state.turns = []
        state.retry = None


def request_data(method, path, **kwargs):
    response = httpx.request(method, API + path, trust_env=False, timeout=60, **kwargs)
    if response.is_error:
        st.error(response.json()["error"]["message"])
        st.stop()
    return response.json()


@st.fragment(run_every=2 if state.get("poll") else None)
def document_list():
    try:
        page = request_data(
            "GET", "/documents", params={"limit": 20, "offset": state.get("offset", 0)}
        )
    except httpx.HTTPError:
        st.error("無法讀取文件清單。")
        return
    st.subheader(f"文件清單 · {page['total']}")
    pending = False
    labels = {
        "queued": "等待中",
        "parsing": "解析中",
        "embedding": "建立索引中",
        "ready": "已完成",
        "failed": "失敗",
    }
    for doc in page["items"]:
        build = doc["latest_build"]
        status = build["state"]
        pending |= status in ("queued", "parsing", "embedding")
        st.text(f"{doc['name']}　·　{labels.get(status, status)}")
        if build["error_code"]:
            st.warning(
                {
                    "NO_TEXT": "沒有可讀文字，掃描檔請先做 OCR。",
                    "PARSE_FAILED": "解析失敗，請確認檔案格式、加密狀態與文字編碼。",
                    "EMBED_FAILED": "索引失敗，請檢查模型後重新上傳。",
                }.get(build["error_code"], "處理失敗")
            )
        for warning in build["warnings"][:5]:
            st.caption(
                warning.replace("NO_TEXT_PAGE_", "無文字頁碼 ").replace(
                    "REUPLOAD_REQUIRED", "模型已變更，請重新上傳"
                )
            )
    if page["total"] > 20:
        index = st.number_input(
            "頁次",
            1,
            (page["total"] + 19) // 20,
            value=1 + state.get("offset", 0) // 20,
        )
        if (index - 1) * 20 != state.get("offset", 0):
            state.offset = (index - 1) * 20
            st.rerun()
    if pending != state.get("poll", False):
        state.poll = pending
        st.rerun()


def library_page():
    st.title("文件庫")
    available = health["capabilities"]["upload"]
    if not available:
        st.warning(
            "找不到 BGE 模型。"
            if health["components"]["embedding"] == "missing"
            else "BGE 模型載入失敗。"
        )
        st.caption("請依 README 放置 model.onnx 與 tokenizer.json，重新啟動後端。")
    st.caption("PDF、DOCX、TXT、Markdown · 單檔上限 20 MiB")
    file = st.file_uploader(
        "選擇文件", type=["pdf", "docx", "txt", "md"], disabled=not available
    )
    if st.button("匯入文件", disabled=not available or not file):
        doc = request_data(
            "POST", "/documents", files={"file": (file.name, file.getvalue())}
        )
        state.offset = 0
        st.success(
            "文件已存在。"
            if doc["active_build_id"]
            else "已收到文件，請查看下方處理狀態。"
        )
    document_list()
    st.divider()
    st.subheader("搜尋原文")
    with st.form("search"):
        query = st.text_input(
            "輸入關鍵字或問題", max_chars=1000, disabled=not available
        )
        submitted = st.form_submit_button("搜尋", disabled=not available)
    if submitted and query.strip():
        items = request_data("POST", "/search", json={"query": query})["items"]
        if not items:
            st.info("目前沒有可搜尋的片段。")
        for item in items:
            show_source(item)


def show_source(item):
    loc = item["location"]
    label = {"page": "頁", "paragraph": "段", "line": "行", "table_row": "表格列"}[
        loc["kind"]
    ]
    st.text(f"{item['name']} · 第 {loc['start']} {label} · 相似度 {item['score']:.3f}")
    st.text(item["text"])


if page == "文件庫":
    if health:
        try:
            library_page()
        except httpx.HTTPError:
            st.error("文件服務連線失敗，請重新檢查。")
    st.stop()

st.title(page)
if mode == "rag":
    st.caption("請先在文件庫匯入文件。每次提問獨立檢索，展開引用即可核對原文。")
else:
    st.caption("僅測試本機模型，每次提問獨立處理，不會檢索文件。")
for turn_mode, question, response in state.turns:
    if turn_mode != mode:
        continue
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        st.text(response["answer"])
        if response["status"] == "insufficient":
            st.caption("請確認文件已完成索引，或補充相關資料。")
        for source in response["sources"]:
            with st.expander(f"引用 [{source['number']}] · 查看原文"):
                show_source(source)

if state.retry and state.retry_mode == mode and not busy:
    st.text(state.retry)
    if st.button("重新送出", disabled=not ready):
        state.pending = state.retry
        st.rerun()

question = st.chat_input("輸入問題", max_chars=1000, disabled=busy or not ready)
if question and question.strip():
    state.pending = question.strip()
    st.rerun()

if busy:
    question = state.pending
    state.retry = question
    state.retry_mode = mode
    st.chat_message("user").text(question)
    st.button("停止生成", on_click=stop)
    output = st.chat_message("assistant").empty()
    output.text("等待模型回應…")
    try:
        result = asyncio.run(run_chat(question, output))
        if result:
            state.turns.append((mode, question, result))
            state.retry = None
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        state.failure = str(exc) if type(exc) is ValueError else "回應中斷，請重試。"
    stop()
    st.rerun()

if "failure" in state:
    st.error(state.pop("failure"))
