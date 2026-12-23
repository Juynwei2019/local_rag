# local_rag

以 Python 前後端與輕量級中文模型建立本地文件問答系統。M1 提供本機模型連線檢查及單輪串流問答。文件匯入、向量檢索及引用將於 M2、M3 開發。

[需求分析與系統架構規劃](docs/local-rag-design.md)

[詳細系統設計與驗收計畫](docs/system-design.md) · [API 契約](docs/api.md) · [SQLite 結構草案](docs/schema.sql)

## 啟動 M1

安裝 uv 和 Ollama，從專案根目錄執行以下指令。首次同步與下載模型需要網路。若 Ollama 尚未運行，先在另一個終端執行 `ollama serve`。建議啟動 Ollama 前設定 `OLLAMA_NO_CLOUD=1` 並使用本地模型。

```bash
uv sync --python 3.11 --frozen
ollama pull qwen3:4b
```

在兩個終端分別啟動後端和前端。請保持單一後端 worker，模型一次只處理一個請求。

```bash
uv run --frozen uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```bash
uv run --frozen streamlit run frontend/app.py
```

開啟 http://127.0.0.1:8501 ，確認側欄模型狀態。若改用已下載的較小模型，啟動後端前將環境變數 `LOCAL_RAG_MODEL` 設為 `ollama list` 顯示的完整名稱，例如 `qwen3:1.7b`。前端預設連接本機 8000 埠，可用 `LOCAL_RAG_API_PORT` 覆蓋。

## 測試

```bash
uv run --frozen pytest -q tests/test_unit.py
uv run --frozen pytest -q tests/test_integration.py
```

整合測試啟動暫時的 HTTP 服務，使用模擬 Ollama 與 Streamlit AppTest，無須下載權重。真機驗收時，先詢問「請用繁體中文解釋向量檢索」，確認逐步顯示回答，再送出較長問題並按「停止生成」。重新提問確認模型可用。清除對話可移除當前工作階段的內容。

## 已實作的 API

- GET `/api/v1/health` 回傳 API、Ollama 與模型安裝狀態。模型已安裝仍可能因記憶體不足等原因無法生成。
- GET `/api/v1/models` 列出 Ollama 模型。
- POST `/api/v1/chat/stream` 接收 `{"question":"你好"}`，以 SSE 回傳 delta 及 done 或 error。M1 直接詢問模型，每次只傳本次問題，來源清單為空。其餘設計文件中的 API 尚待實作。
