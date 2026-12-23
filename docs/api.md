# 本地 RAG HTTP 契約 v1

配合[系統設計](system-design.md)。服務根路徑為 http://127.0.0.1:8000/api/v1。預設使用 UTF-8 JSON。識別碼為後端產生的 UUID 字串，範例以 d1、b1、c1 縮寫。時間使用 UTC RFC 3339。所有回應附 X-Request-ID。

## 端點清單

下表以「欄位名?」表示選填。清單以 items 包裝，文件與對話支援 offset（預設 0）、limit（1–100，預設 20），依建立時間及 ID 倒序，另回傳 total。

| 方法與路徑 | 輸入 | 成功結果 |
| --- | --- | --- |
| GET /health | 無 | 200，回報狀態與能力，部分依賴故障仍可查 |
| GET /models | 無 | 200，items 含已載入模型的 name、size_bytes，未載入時為空陣列 |
| POST /documents | multipart/form-data，單一 file | 202，文件摘要。相同內容已有可用或處理中版本回 200 |
| GET /documents | 分頁 | 200，文件摘要清單 |
| GET /documents/{id} | 文件 ID | 200，單筆摘要，供輪詢 |
| POST /search | SearchInput | 200，items 為 Source 陣列，無結果回空陣列 |
| POST /chat | ChatInput | 200，Answer |
| POST /chat/stream | ChatInput | 200，text/event-stream |
| POST /documents/{id}/reindex（P1） | 無 body | 202，新建置的文件摘要 |
| DELETE /documents/{id}（P1） | 無 body | 202，deleting 為 true，清除後查詢回 404 |
| GET /conversations（P1） | 分頁 | 200，items 含 id、title、created_at |
| GET /conversations/{id}（P1） | 對話 ID | 200，id、title、turns，依 position 排序，每輪含 question、answer、citations |
| DELETE /conversations/{id}（P1） | 對話 ID | 204，無 body |

### 健康狀態與文件摘要

```json
{"status":"degraded","components":{"api":"ok","sqlite":"ok","chroma":"ok","embedding":"ok","model":"missing"},"capabilities":{"upload":true,"search":true,"chat":false,"direct":false}}
```

status 為 ok 或 degraded。元件狀態為 ok、unavailable、missing 或 unknown。生成模型載入後即可使用獨立問答。空知識庫仍可使用搜尋。

```json
{"id":"d1","name":"員工手冊.pdf","bytes":20480,"created_at":"2026-01-01T00:00:00Z","deleting":false,"active_build_id":"b1","latest_build":{"id":"b1","state":"ready","error_code":null,"warnings":[]}}
```

latest_build 描述最新嘗試，active_build_id 可為 null。初次建置失敗時顯示 latest_build.error_code，例如 NO_TEXT、PARSE_FAILED、EMBED_FAILED。重建失敗仍可保留舊 active_build_id。警告為字串陣列，例如 NO_TEXT_PAGE_3。

### 查詢與問答

M3 的兩個問答端點共用 ChatInput。預設 mode 為 `rag`，需要 Qwen3 和 BGE，對應 capabilities.chat。明確指定 `direct` 才會略過檢索與引用檢查，僅需 Qwen3，對應 capabilities.direct。此模式不送出 sources 事件，Answer.sources 為空。缺少所需模型時回傳 HTTP 503。串流建立後的錯誤改以 error 事件傳送。

SearchInput 需要 query，ChatInput 需要 question。兩者均去除首尾空白後限制 1–1000 字，top_k 選填，範圍 1–10，預設 5。P1 新增非空 document_ids 陣列，省略時搜尋全部可用文件，有未知 ID 則拒絕整次請求。P1 ChatInput 可指定 conversation_id，省略時建立新對話並在 Answer 回傳識別碼。P0 拒絕尚未支援的欄位。

```json
{"question":"請假要提前多久申請？","top_k":5}
```

Answer 的 status 為 answered 或 insufficient。sources 只列實際引用，以下陣列元素即 Source 結構。檢索分數為 cosine 相似度，未來混合排序時另提供 rank_score。

```json
{
  "status":"answered",
  "answer":"請提前三個工作日申請。[1]",
  "sources":[{"number":1,"document_id":"d1","chunk_id":"c1","name":"員工手冊.pdf","location":{"kind":"page","start":12,"end":12},"text":"請假須提前三個工作日申請。","score":0.86}]
}
```

### 串流事件

前端以支援 POST 的 HTTP 串流客戶端讀取 SSE。每個事件以空行結束。sources 提供候選來源，delta 只供暫時顯示。done 的資料為完整 Answer，取代暫存內容。若檢索階段就缺乏證據，可直接送出以下事件。

```text
event: done
data: {"status":"insufficient","answer":"目前知識庫中沒有足夠的相關資料","sources":[]}

```

正常順序為 sources → 零或多個 delta → done。sources 資料為包含 Source 陣列的 items 物件，delta 資料為含 text 的物件。開始串流後錯誤以 error 事件結束，格式同下方錯誤物件。done 與 error 互斥。連線提前結束視為中斷，不自動重送。首字等待暫定 120 秒，後續閒置上限 60 秒，逾時取消上游請求。

## 錯誤與復原

```json
{"error":{"code":"MODEL_UNAVAILABLE","message":"請確認本機 Qwen3 模型檔案並重新啟動後端。","retryable":true,"request_id":"r1"}}
```

| HTTP | 代碼 | 前端處理 |
| --- | --- | --- |
| 404 | NOT_FOUND | 重新整理文件或對話 |
| 409 | BUILD_IN_PROGRESS、DOCUMENT_NOT_READY | 顯示建置狀態，待完成後重試 |
| 413 / 415 | FILE_TOO_LARGE、UNSUPPORTED_TYPE | 提示大小或支援格式 |
| 422 | INVALID_INPUT、CONTEXT_LIMIT | 標示欄位或提示縮短問題 |
| 429 | BUSY | 單次僅一個生成請求，依 Retry-After 秒數提示 |
| 500 | INTERNAL_ERROR | 顯示請求識別碼，不傳出堆疊或檔案路徑 |
| 502 | CITATION_INVALID | 清除未驗證回答，允許重新提問 |
| 503 | MODEL_UNAVAILABLE、INDEX_UNAVAILABLE | 重新檢查相依元件 |
| 504 | GENERATION_TIMEOUT | 釋放生成資源，提示改用較小模型 |
