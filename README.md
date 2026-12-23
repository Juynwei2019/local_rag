# local_rag

以 Python 前後端與輕量級中文模型建立本地文件問答系統。M1 提供本機模型連線檢查及單輪串流問答。M2 提供文件匯入及原文搜尋。M3 將每次提問與本機文件檢索串接，並提供可展開的原文引用。

[需求分析與系統架構規劃](docs/local-rag-design.md)

[詳細系統設計與驗收計畫](docs/system-design.md) · [API 契約](docs/api.md) · [SQLite 結構草案](docs/schema.sql)

## 啟動前準備

安裝 uv，在專案根目錄執行以下指令。前後端均為 Python。FastAPI 在同一程序內透過 ONNX Runtime 的 Python API 使用 CPU 推論，不需要另外啟動模型服務。ONNX Runtime、NumPy 和分詞器包含原生程式庫。

```bash
uv sync --python 3.11 --frozen
```

### 本機問答模型

準備 Qwen3 的 ONNX Q4 模型。以下以小型 0.6B 為例，首次下載需要網路，也可在其他機器下載後離線複製。若使用其他權重，請選擇相同介面的標準 Qwen3 聊天模型。

```bash
uv run hf download onnx-community/Qwen3-0.6B-ONNX --include "config.json" --include "tokenizer.json" --include "onnx/model_q4.onnx*" --local-dir data/qwen3
```

預設目錄如下，若權重另有外部資料檔，須保持模型提供者的相對路徑。

```text
data/qwen3/
├── config.json
├── tokenizer.json
└── onnx/
    └── model_q4.onnx
```

舊設定 `LOCAL_RAG_MODEL` 已停用。請以 `LOCAL_RAG_LLM_DIR` 指向含 config.json 的目錄，重啟 FastAPI 即可切換。模型須提供 input_ids、attention_mask、position_ids 和各層 past_key_values，輸出 logits 與 present 快取。不能直接載入 GGUF 或 safetensors。

每次獨立處理問題與當次檢索結果，採非思考模式及貪婪解碼。含模板的輸入上限為 3200 token，最多生成 768 token。模型未就緒時僅停止問答，文件庫可獨立運作。只使用文件庫可略過此步驟。

### 文件庫模型

準備 [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 的 ONNX 版本，將同一版本的 `model.onnx` 與 `tokenizer.json` 放入 `data/bge/`，或以 `LOCAL_RAG_BGE_DIR` 指向該目錄。模型須接受 int64 的 BERT 輸入，第一個輸出為 512 維 token 隱藏狀態或已池化的句向量。後端採 CPU 推論、CLS 池化與 L2 正規化。

若只有原始模型，可在可連線至 Hugging Face 的機器以 Optimum 匯出，再將檔案複製到本機。以下是參考指令，需額外下載匯出工具與權重。

```bash
uvx --python 3.11 --from 'optimum[onnxruntime]' optimum-cli export onnx --model BAAI/bge-small-zh-v1.5 --task feature-extraction data/bge
```

後端只在啟動時載入本機模型，不會自動下載。若模型缺失或無法載入，仍可瀏覽文件清單及使用獨立問答。更換模型或 tokenizer 後，需要重新上傳文件以建立相容的索引。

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
uv run --frozen pytest -q tests/test_integration.py tests/test_documents.py tests/test_llm.py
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
