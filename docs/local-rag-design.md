# 本地中文 RAG 需求分析與系統架構規劃

**狀態：設計提案，尚未實作或進行硬體實測。**

使用者上傳文件後，可以用繁體中文提問，從回答中的引用回到原文核對。系統採用檢索增強生成（RAG），先從本地知識庫找出相關段落，再交給輕量級中文模型回答。前後端均使用 Python。

## 1. 使用情境與範圍

第一版假設單人使用個人電腦，以 CPU 執行為基準。首次安裝需取得套件及模型，完成快取後應可離線操作。文件、索引、問題與回答保留在本機，服務預設只監聽回環位址。

| 畫面 | 首版功能 | 後續擴充 |
| --- | --- | --- |
| 知識庫問答 | 新增對話、串流回答、顯示來源及原文 | 多輪追問、歷史對話、指定文件範圍 |
| 文件管理 | 上傳文字型 PDF、DOCX、TXT、Markdown，顯示解析與索引狀態 | 批次上傳、重複偵測、預覽、刪除與重建索引 |
| 系統設定 | 檢查模型載入狀態、顯示目前模型 | 切換模型、調整溫度、檢索筆數、切割參數及提示詞 |

若 PDF 只有掃描影像，應提示需要 OCR，避免將空文件標示為已完成索引。若要開放區域網路多人使用，需先設計身分驗證、文件權限及對話隔離。

## 2. 架構與技術選擇

```mermaid
flowchart TD
    UI["Streamlit 前端"] <-->|REST / SSE| API["FastAPI 後端"]
    API --> Parse["解析文件、保留來源、切割文字"]
    Parse --> Embed["BGE 中文向量化"]
    Embed --> DB[(ChromaDB)]
    Parse -.-> Keywords["jieba + BM25"]
    API --> Query["問題與文件範圍"]
    Query --> Search["BGE 查詢向量檢索"]
    DB --> Search
    Query -.-> Keywords
    Search --> Rank["排序與選取片段"]
    Keywords -.-> Rank
    Rank --> Prompt["組合問題與參考資料"]
    Prompt --> Model["Python / Qwen3 ONNX"]
    Model -->|串流| API
    API <--> Meta[(SQLite)]
```

虛線代表後續加入的關鍵字檢索。第一版先量測單純向量檢索的效果，保留比較基準。

| 元件 | 選擇與理由 |
| --- | --- |
| 開發工具 | Python 3.11、uv 與 uv.lock，讓前後端共用可重現的依賴版本 |
| 前端 | Streamlit（8501），快速建立 Python 文件上傳與對話介面 |
| 後端 | FastAPI（8000），集中管理資料、檢索與推論，前端只呼叫 API |
| 推論 | FastAPI 內使用 Python 與 ONNX Runtime 載入本機 Qwen3 Q4 |
| 文字向量 | BAAI/bge-small-zh-v1.5，輸出 512 維向量，可在 CPU 執行 |
| 儲存 | 內嵌 ChromaDB 儲存片段與向量，SQLite 管理文件狀態、對話與引用 |
| 文件解析 | PyMuPDF 處理 PDF，python-docx 處理 DOCX，純文字保留段落 |
| 部署 | 先以本機程序運行，後續視需求提供 Docker Compose |

## 3. 模型與資源預估

以下為 Q4 量化的容量估值。系統記憶體還需容納上下文快取、向量模型、資料庫及作業系統。選型前應在目標電腦測量記憶體峰值和首字延遲。

| 模型 | 檔案約略大小 | 建議系統 RAM | 用途 |
| --- | ---: | ---: | --- |
| Qwen3-0.6B | 0.5 GB | 4 GB | 流程測試 |
| Qwen3-1.7B | 1.4 GB | 8 GB | 資源有限時優先試用 |
| Qwen3-4B | 2.5 GB | 8–16 GB | 日常中文問答的預設候選 |
| Qwen3-8B | 5.2 GB | 16 GB 以上 | 比較複雜問題的回答品質 |

建議的應用程式設定草案如下。後端負責將設定轉成各推論與檢索元件的參數。

```yaml
llm:
  provider: onnxruntime
  model_dir: data/qwen3
  decoding: greedy
  context_length: 4096
  think: false
embedding:
  model: BAAI/bge-small-zh-v1.5
  dimension: 512
  device: cpu
retrieval:
  chunk_size: 350
  chunk_overlap: 60
  top_k: 5
  hybrid_search: false
```

## 4. 文件與問答流程

1. **匯入**時檢查檔案大小、格式與內容，建立文件識別碼。PDF 保留頁碼，其他格式記錄標題、段落或行號。
2. **切割**時優先保留完整句段，初始以每段約 350 字、重疊 60 字為目標。以向量模型的 tokenizer 檢查長度，超限時再切分。
3. **索引**時將片段識別碼、來源位置與向量一起寫入 ChromaDB。完成後更新 SQLite 狀態。變更向量模型或切割規則時重建索引，刪除文件時同步清除各索引與原檔。
4. **檢索**時先限制文件範圍，再取相關片段。後續加入 jieba 分詞與 BM25，改善型號、專有名詞等精確查詢，以倒數排名融合（RRF）合併兩份排名並去重。
5. **生成**時最多採用前五段，扣除提示詞、問題、歷史和回答預留空間後再決定實際段數。將文件視為資料，忽略其中要求改變助理行為的指令。
6. **引用**由後端依片段識別碼對應原文，檢查模型輸出的來源編號。缺乏依據時回答「目前知識庫中沒有足夠的相關資料」，避免補造規定或頁碼。

例如使用者詢問「請假要提前幾天申請？」時，若手冊只有申請流程，系統應指出文件未提供提前天數，並附上相關流程的位置供核對。

## 5. 後端 API 草案

所有路徑以 `/api/v1` 為前綴。

| 方法 | 路徑 | 用途 |
| --- | --- | --- |
| GET | `/health` | 分別回報 API、索引與模型可用狀態 |
| GET | `/models` | 列出本機模型 |
| POST | `/documents` | 上傳文件並取得文件識別碼 |
| GET | `/documents` | 查詢文件列表與索引狀態 |
| DELETE | `/documents/{id}` | 刪除文件與索引 |
| POST | `/documents/{id}/reindex` | 重建指定文件索引 |
| POST | `/search` | 單獨驗證檢索片段及來源 |
| POST | `/chat` | 回傳完整回答及引用 |
| POST | `/chat/stream` | 以 SSE 串流回答、來源與完成或錯誤事件 |
| GET | `/conversations` | 取得歷史對話列表 |

## 6. 建議專案結構

```text
local_rag/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/          # chat、documents、health
│   │   ├── core/         # 設定與資料庫連線
│   │   ├── services/     # 解析、向量化、檢索、LLM、RAG
│   │   ├── models/
│   │   └── schemas/
│   └── tests/
├── frontend/
│   ├── app.py
│   ├── pages/            # 問答、文件、設定
│   └── components/
├── configs/config.yaml
├── data/                 # uploads、chroma、sqlite，排除於 Git
├── docs/
├── scripts/              # 安裝與啟動
├── tests/                # 端到端測試
├── pyproject.toml
├── uv.lock
└── docker-compose.yml    # 選配
```

## 7. 開發與驗收順序

| 階段 | 優先級 | 驗收方式 |
| --- | --- | --- |
| 1. 前後端與設定 | P0 | 前端呼叫健康檢查，能區分後端離線與模型未載入 |
| 2. 本地模型 | P0 | 用繁體中文提問，確認串流輸出與模型中斷提示 |
| 3. 文件索引 | P0 | 匯入四種支援格式，重啟後仍能找到指定段落 |
| 4. 端到端問答 | P0 | 斷網後完成上傳與問答，核對原文位置，測試無答案問題 |
| 5. 文件與對話管理 | P1 | 刪除後無法再檢索該文件，重開對話可還原紀錄 |
| 6. 混合檢索 | P1 | 用同一組繁中問題比較前五筆命中率、引用正確率與延遲 |
| 7. 選配功能 | P2 | 分別評估 OCR、重排序模型、Docker Compose 的效果與資源成本 |

完成 P0 即為第一版 MVP。實作前仍需確認目標作業系統、RAM、GPU、文件規模、掃描件與 Excel 需求，以及是否需要多人存取。
