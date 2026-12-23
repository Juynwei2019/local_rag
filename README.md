# local_rag

[Windows 安裝說明](安裝說明.md)

以 Python 前後端與輕量級中文模型建立本地文件問答系統。M1 提供本機模型連線檢查及單輪串流問答。M2 提供文件匯入及原文搜尋。M3 將每次提問與本機文件檢索串接，並提供可展開的原文引用。

[需求分析與系統架構規劃](docs/local-rag-design.md)

[詳細系統設計與驗收計畫](docs/system-design.md) · [API 契約](docs/api.md) · [SQLite 結構草案](docs/schema.sql)

## Windows 安裝與下載模型（PowerShell）

先安裝 Git 和 [uv](https://docs.astral.sh/uv/)。已下載專案者直接從專案根目錄執行同步與下載即可。

```powershell
git clone -b dev https://github.com/Juynwei2019/local_rag.git
cd local_rag
uv sync --python 3.11 --frozen
.\.venv\Scripts\python.exe download_models.py
```

uv 會建立專案專用的 `.venv`。若已啟用該環境，下載指令可簡寫為 `python download_models.py`。其他平台可用 `uv run --frozen python download_models.py`。

首次執行需連線到 Hugging Face。程式使用 Hub 的下載進度顯示，下載後透過後端載入模型。兩個模型均成功才回傳 0。FastAPI 直接用 ONNX Runtime 在 CPU 執行推論，無需其他模型服務。

| 預設來源 | 目錄 | 用途 |
| --- | --- | --- |
| [Qwen3-0.6B ONNX Q4](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX) | `data/qwen3` | 生成回答 |
| [BGE-small-zh-v1.5 ONNX](https://huggingface.co/Xenova/bge-small-zh-v1.5) | `data/bge` | 中文檢索，直接使用已轉換的權重 |

### 選擇模型（選用）

```powershell
# 僅下載向量模型
uv run --frozen python download_models.py --only bge

# 僅下載較大的生成模型，並在同一個後端終端指定位置
uv run --frozen python download_models.py --only qwen --size 1.7B
$env:LOCAL_RAG_LLM_DIR = "data/qwen3-1.7B"
```

可選 0.6B、1.7B、4B。4B 預設放在 `data/qwen3-4B`。若已設定 `LOCAL_RAG_LLM_DIR` 或 `LOCAL_RAG_BGE_DIR`，下載程式及後端都會優先使用該路徑。切換規格前請先指定新的空目錄或清除舊環境變數。切換 BGE 後需重新匯入文件。

### 重試及離線安裝

- 已能載入的模型會略過下載。下載中斷可重跑原指令，暫存目錄以 `.partial` 結尾。
- 既有非空目錄若無法載入，程式會回報失敗並保留檔案。先備份並移走該目錄，再重新執行。
- 若無法連線，可在能連線的電腦執行相同指令，再複製完整模型目錄。Qwen3 需要 config.json、tokenizer.json、onnx/model_q4.onnx 及其外部權重檔。BGE 需要 model.onnx 和 tokenizer.json。後端啟動時只讀本機檔案。
- 下載後重新啟動後端，使用 `Invoke-RestMethod http://127.0.0.1:8000/api/v1/health` 檢查 model 與 embedding 元件均為 ok。

## 啟動服務

在兩個終端分別啟動後端和前端。請保持單一後端 worker，模型一次只處理一個請求。

```bash
uv run --frozen uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```bash
uv run --frozen streamlit run frontend/app.py
```

開啟 http://127.0.0.1:8501 ，確認側欄模型狀態。前端預設連接本機 8000 埠，可用 `LOCAL_RAG_API_PORT` 覆蓋。

## 使用文件庫

在側欄選擇「文件庫」，選取文字型 PDF、DOCX、UTF-8 TXT 或 Markdown（.md），按「匯入文件」。每次限一檔，最大 20 MiB。解析上限為 60 秒、200 萬字與 5 萬個文字區塊，DOCX 解壓上限為 100 MiB。掃描文件請先自行做 OCR。

當狀態為「已完成」，可在「搜尋原文」輸入問題，查看前五筆片段的原文、位置和餘弦相似度。相似度不代表答案正確率。PDF 使用實體頁碼，DOCX 段落及表格列各自從 1 編號，純文字以行號定位。

相同內容只建立一份文件，失敗時可重送。預設資料目錄為 `data/`，可透過 `LOCAL_RAG_DATA_DIR` 調整，模型路徑獨立設定。原檔、SQLite 和 ChromaDB 保存於本機，未加密。請限制檔案權限並在服務停止後備份。目前尚無刪除介面。

驗收可匯入含「請假須提前三個工作日」的範例文件，搜尋「休假申請期限」，核對位置及原文。重啟後端再搜尋一次確認資料持久化。

## 文件問答

1. 確認 BGE 與 Qwen3 均已載入。在「文件庫」匯入含「請假須提前三個工作日申請」的文件，等待狀態變成「已完成」。
2. 切換到「文件問答」，輸入「請假要提前多久申請？」。後端預設取五段原文，按排名移除超出模型輸入預算的片段。每次獨立檢索，不帶入上一輪對話。
3. 串流期間顯示草稿。完成後展開「引用 [1]」核對檔名、位置與原文。系統檢查引用編號是否存在，仍需自行判斷原文是否支持回答。
4. 再問文件未提及的罰款金額。沒有候選片段，或模型按提示回報資料不足時，介面應顯示「目前知識庫中沒有足夠的相關資料」。模型可能誤判資料是否充分。回答缺少引用或編號無效時會捨棄草稿，保留問題供重試。

「模型測試」可在沒有 BGE 時直接詢問 Qwen3。文件問答不會自動切換到此模式。兩種模式的訊息分開顯示，清除對話會清空兩者。對話只保留在目前的 Streamlit 工作階段。

## 測試

```bash
uv run --frozen pytest -q tests/test_unit.py
uv run --frozen pytest -q tests/test_integration.py tests/test_documents.py tests/test_llm.py tests/test_download.py
```

文件測試使用真實 SQLite、ChromaDB、測試向量及小型 ONNX 測試模型，未評估 BGE 語意品質。整合測試啟動暫時的 HTTP 服務，使用本機 ONNX 測試模型、可控制的串流及 Streamlit AppTest，無須下載權重。在「模型測試」驗收時，先詢問「請用繁體中文解釋向量檢索」，確認逐步顯示回答，再送出較長問題並按「停止生成」。重新提問確認模型可用。清除對話可移除當前工作階段的內容。

## 已實作的 API

- GET `/api/v1/health` 回傳 API、生成模型及向量模型狀態。模型已安裝仍可能因記憶體不足等原因無法生成。
- GET `/api/v1/models` 列出後端已載入的生成模型目錄名與權重大小，未載入時為空清單。
- POST `/api/v1/chat` 接收 `{"question":"請假期限？","top_k":5}`，回傳 status、answer 和實際引用的 sources。
- POST `/api/v1/chat/stream` 使用相同輸入，以 SSE 傳送候選來源、草稿及最終結果。兩個端點都預設 `mode="rag"`。舊版直接問答客戶端需明確傳入 `"mode":"direct"`。
- POST `/api/v1/documents` 以 multipart 欄位 `file` 上傳，回傳 202，重複文件回傳 200。
- GET `/api/v1/documents` 列出文件，GET `/api/v1/documents/{id}` 查詢狀態。
- POST `/api/v1/search` 接收 `{"query":"休假申請期限","top_k":5}`，回傳原文、來源及分數。
