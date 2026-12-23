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
        client.stream("POST", API + "/chat/stream", json={"question": question}) as res,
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
                    output.text(partial + "▌")
                elif kind == "done":
                    return data["answer"]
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
busy = bool(state.pending)

with st.sidebar:
    st.title("Local RAG")
    st.button("重新檢查連線", disabled=busy)
    ready = False
    try:
        health = (
            httpx.get(API + "/health", timeout=5, trust_env=False)
            .raise_for_status()
            .json()
        )
        ready = health["capabilities"]["chat"]
        st.caption("目前模型")
        st.text(health["model"])
        if ready:
            st.success("本機模型已安裝")
        elif health["components"]["ollama"] != "ok":
            st.warning("Ollama 未連線，請啟動服務。")
            st.code("ollama serve")
        else:
            st.warning("請先下載模型，再重新檢查連線。")
            st.code("ollama pull " + health["model"])
    except (httpx.HTTPError, ValueError, KeyError):
        st.error("無法連線至後端，請啟動 FastAPI。")
        st.code("uv run uvicorn backend.app.main:app")
    if st.button("清除對話", disabled=busy):
        state.turns = []
        state.retry = None

st.title("本機問答")
st.caption("模型連線測試 · 每次提問獨立處理，尚未使用文件檢索。")
for question, response in state.turns:
    st.chat_message("user").text(question)
    st.chat_message("assistant").text(response)

if state.retry and not busy:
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
    st.chat_message("user").text(question)
    st.button("停止生成", on_click=stop)
    output = st.chat_message("assistant").empty()
    output.text("等待模型回應…")
    try:
        result = asyncio.run(run_chat(question, output))
        if result:
            state.turns.append((question, result))
            state.retry = None
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        state.failure = str(exc) if type(exc) is ValueError else "回應中斷，請重試。"
    stop()
    st.rerun()

if "failure" in state:
    st.error(state.pop("failure"))
