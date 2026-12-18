# Step 1｜手寫 Agent 核心（第 1 到 3 週，教材第 1 到 4 章）

> 目標：不靠 LangChain，自己寫出一個能用工具、會管理上下文、有記憶、能查知識庫、能接 MCP 的 Agent。
> 學完要能在白板上畫出 agent loop，並說明每個設計背後的取捨。

## 時程

| 週 | 閱讀 | 實作 | 練習 |
|---|---|---|---|
| 第 1 週 | 第 1 章、第 2 章 2.1 到 2.5 | Lab 01 | 練習 1-1 到 1-3 |
| 第 2 週 | 第 2 章 2.6 到 2.7、第 3 章 | Lab 02、03、04 | 練習 2-1 到 3-3 |
| 第 3 週 | 第 4 章 | Lab 05 | 練習 4-1 到 4-3，整理面試題答案 |

建議每次的節奏：先讀章節（約 1 小時）→ 讀對應的 `agentlab/*.py`（30 分鐘）→ 跑 Lab 並觀察輸出 → 做練習。

## 環境設定

```bash
git clone https://github.com/jim408401/ai-agent-lab.git && cd ai-agent-lab

# 1. 建立並啟動虛擬環境（需要 Python 3.10 以上）
python3 --version            # macOS 內建多半是 3.9，太舊就先 brew install python@3.12
python3 -m venv .venv
source .venv/bin/activate    # Windows：py -m venv .venv 後執行 .venv\Scripts\activate
which python                 # 確認指向 .../ai-agent-lab/.venv/bin/python

# 2. 把本專案安裝進虛擬環境（一定要做，否則會出現 No module named 'agentlab'）
python -m pip install -e ".[dev]"

# 3. 設定模型
cp .env.example .env         # 填入模型設定，見下方說明

# 4. 測試與執行
python -m pytest             # 應顯示 25 passed，不需要 API key
python labs/step1/01_agent_loop.py
```

**為什麼都寫成 `python -m ...`？** 啟動虛擬環境後，`python` 一定是 `.venv` 裡的版本。直接打 `pytest` 或 `pip` 時，如果虛擬環境裡還沒裝，shell 會找到系統全域的版本，它看不到虛擬環境裡的套件。用 `python -m pytest`、`python -m pip` 可以避免這個問題。

**`-e` 是什麼？** 可編輯安裝。`agentlab/` 不是 PyPI 上的套件，而是這個 repo 自己的程式碼；`-e` 讓 Python 直接讀 repo 裡的檔案，你改完程式碼會立刻生效，不用重新安裝。

**用 Ollama 跑本機模型（免費）**：安裝 Ollama 後下載模型，`.env` 寫成：

```bash
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama           # Ollama 不檢查 key，任意字串即可
LLM_MODEL=gemma4:e4b         # 或 qwen3:4b（教材第 2 章使用）
EMBED_MODEL=bge-m3:latest    # 可選：開啟 Lab 04 的向量混合檢索
```

小模型的工具呼叫比較不穩。如果模型只回文字、畫面上沒有出現 🔧，換一個模型比較看看，這本身就是很好的觀察材料。

**常見問題**

| 症狀 | 原因與解法 |
|---|---|
| `zsh: command not found: python` | macOS 只有 `python3`。建立虛擬環境時用 `python3`，啟動後就能用 `python` |
| `No module named 'agentlab'` | 還沒在虛擬環境裡執行 `python -m pip install -e ".[dev]"` |
| pytest 錯誤路徑出現 `/Library/Frameworks/...` | 用到了系統全域的 pytest，改用 `python -m pytest` |
| VS Code 跳出 `python.terminal.useEnvFile` 提示 | 按 Don't Show Again 即可，程式會自己讀 `.env` |
| 請求 `localhost:11434` 連線失敗 | Ollama 沒有在執行，打開 Ollama app 或執行 `ollama serve` |

---

## 第 1 章｜AI Agent 入門 → Lab 01

**核心觀念**
- **Agent = LLM + 上下文 + 工具**。LLM 是大腦（決策），上下文是目前的決策視野，工具是感官與手腳。
- 另一個角度是 **Model + Harness**：模型只負責「決定」，Harness（你寫的程式）負責組裝上下文、驗證並執行工具、維護狀態、施加約束。在模型固定時，Harness 的品質決定 Agent 的表現，這就是「Harness 工程」。
- **觀測空間與動作空間**：模型看不到的資料就無法判斷，沒有權限的動作就做不到。調整這兩個空間是最直接的改善手段。
- **ReAct 迴圈**：思考 → 行動（呼叫工具）→ 觀測（工具結果）→ 再思考，直到能回答。
- **工作流 vs 自主 Agent**：步驟固定就用工作流（可預測、便宜），步驟要看中途結果才能決定時才用 Agent。
- **護欄**：高風險動作（付款、刪除、寄信）要做成權限明確、可稽核、必要時要人工確認的專用工具。

**對應程式碼**：`agentlab/agent.py`（約 100 行的完整迴圈）、`agentlab/tools.py`（從 Python 函式自動產生 JSON Schema）。

**Lab 01 觀察**：同一輪裡的多個 tool call、工具報錯後模型如何自我修正、每輪 messages 數量的增長。

**練習**
- 1-1 在 `01_agent_loop.py` 加一個 `convert_currency(amount, from_ccy, to_ccy)` 工具（先用固定匯率），問「2990 台幣是多少日圓」。
- 1-2 把 `max_turns` 設成 1，問一個需要兩步的問題，觀察 `stop_reason`。思考：生產環境中達到上限時應該回給使用者什麼？
- 1-3 故意把 `get_weather` 的 description 改得很模糊（例如只寫 "weather"），再問「東京冷不冷」，看模型的選擇是否改變。

## 第 2 章｜上下文工程 → Lab 01、02

**核心觀念**
- API 的上下文由 system、user、assistant、tool 四種訊息組成；每個 `tool_call` 都必須有對應 `tool_call_id` 的 tool 訊息，否則下一次呼叫會失敗。
- **KV Cache / Prompt Cache 友善設計**：穩定的內容（system prompt、工具定義）放最前面且不要變動，變動的內容附加在最後。改動前綴會讓快取失效，成本和延遲都上升。
- **Agent 狀態列**：計數、上限、TODO、目前時間這類資訊由程式維護，附在請求最後面，不要讓模型每次從長軌跡裡重新數。程式也要負責真正擋下超限的動作。
- **上下文壓縮**的三個目的：控制長度與成本、把重複資訊整理成知識、讓長任務能持續。壓縮時保留決策、約束、失敗紀錄、引用來源，並且不能拆開 tool call 與其結果。
- **Context Rot**：即使視窗還沒滿，過長或混雜的上下文也會讓表現變差。
- **Skills**：把領域流程寫成可按需載入的說明文件（`SKILL.md`），平常只放名稱與簡介在上下文中。

**對應程式碼**：`agentlab/context.py`（`StatusBar`、`Compressor`）。

**Lab 02 觀察**：實驗 A 有無狀態列時模型是否會「再打第 4 通」；實驗 B 中 `stats` 什麼時候出現 truncations、什麼時候出現 summaries。

**練習**
- 2-1 讓 `StatusBar` 也顯示「距離上一則使用者訊息經過多久」（教材 2.6.2 的旁通道資訊）。
- 2-2 用教材 2.6.4 的公式算算看：狀態 100 token、注入 10 次、快取價格 0.1 倍，什麼情況下「每輪替換」比「持久追加」便宜？我們的實作屬於哪一種？
- 2-3 實作第三種壓縮：把「已完成的子任務」整段換成一行結果（例如「LangGraph：已查證，見 URL」），比較 token 與答案品質。

## 第 3 章｜使用者記憶和知識庫 → Lab 03、04

**核心觀念**
- 記憶分三種：對話軌跡（執行依據）、長期記憶（跨會話背景）、業務狀態（任務進度）。
- 四種儲存格式：Simple Notes、Enhanced Notes、JSON Cards、Advanced JSON Cards（多了 person、relationship、backstory）。建議混合使用。
- **用穩定的 key 更新單一事實**，不要讓模型每次重寫整份記憶；教材實驗 3-2 中重寫導致舊訂閱資料消失。
- 先寫變更日誌、再建目前狀態，方便稽核與回溯。記憶要做脫敏，不存密碼與卡號。
- RAG 基礎：分塊（含重疊）、稠密向量、稀疏 BM25、**混合檢索 + RRF 融合**、重排。
- **上下文感知檢索**：為每個分塊補上文件標題與章節，避免分塊脫離背景後看不懂。
- **Agentic RAG**：把檢索變成工具，由模型決定要不要再查、查什麼。簡單問題用一次檢索就好，多跳問題才需要 Agentic。
- 知識庫要管理版本與生效日期，權限過濾要在檢索層做，避免把別人的資料送進上下文。

**對應程式碼**：`agentlab/memory.py`、`agentlab/rag.py`（自己實作 BM25、中文 bigram 斷詞、RRF）。

**Lab 03 觀察**：第二天的全新 Agent 是否能只靠記憶回答訂閱總額；打開 `labs/.memory/user.log.jsonl` 看每次變更。

**Lab 04 觀察**：預設問題需要三跳（商品類別 → 依購買日期選政策版本 → 該版本的規定）。比較一般 RAG 與 Agentic RAG 的答案與查詢次數。正確答案是「不能退，7 天內可換貨一次」。

**練習**
- 3-1 在 `MemoryStore` 加上「衝突偵測」：存入的 key 已存在且內容差異很大時，在回傳訊息中提醒模型確認。
- 3-2 設定 `EMBED_MODEL` 打開混合檢索，用 5 個你自己寫的問題比較 `mode="sparse"`、`"dense"`、`"hybrid"` 的前 3 名結果。
- 3-3 在知識庫中新增一份與現有政策矛盾的文件（例如門市公告），看 Agent 如何處理，並思考該在資料層還是提示詞解決。

## 第 4 章｜工具 → Lab 05

**核心觀念**
- 工具五類：感知、執行、協作、事件觸發、使用者溝通。
- **ACI（Agent-Computer Interface）**：工具要圍繞 Agent 的任務設計，不是把每個 API 端點包一層。功能相近的合併（例如 `read_document(file_type)`）。
- 工具描述要寫清楚：**什麼時候用**、輸入格式（附範例）、搜尋範圍、回傳結構、代價；1 到 5 個呼叫範例可以明顯提升準確率。
- 通用執行器（程式碼直譯器、終端機）+ Skill 很強大，但要配沙盒；高風險操作用專用工具。
- **MCP** 統一了工具的發現（`tools/list`）與呼叫（`tools/call`），寫一次 server，所有支援 MCP 的客戶端都能用。
- 工具太多時：分層組織、按需載入、讓模型主動搜尋工具。
- **Code Mode**：讓模型寫程式一次串起多個工具呼叫，中間結果留在執行環境，只把需要的回傳上下文。

**對應程式碼**：`mcp_servers/kb_server.py`（MCP server）、`agentlab/mcp_bridge.py`（把任何 MCP server 的工具接進我們的 Agent）。

> 注意：本 repo 使用 MCP Python SDK 2.x（`MCPServer`、`mcp.client.Client`）。網路上很多教學還是 1.x 的 `FastMCP` 與 `ClientSession`，概念相同，名稱不同。

**Lab 05 觀察**：工具清單是從 server 動態取得的，Agent 程式完全不需要知道有哪些工具。

**練習**
- 4-1 把 kb_server 接到 Claude Code 或 Claude Desktop：`claude mcp add lab-kb -- python /絕對路徑/mcp_servers/kb_server.py`，直接用自然語言問退貨問題。
- 4-2 在 kb_server 新增一個 `create_return_request(order_id, reason)` 執行類工具。思考：哪些檢查要放在 server 端？要不要人工確認？
- 4-3 用 `MCPToolset` 同時接兩個 server（例如加上官方的 filesystem server），用 `prefix` 避免名稱衝突。

---

## 面試常見題（Step 1 範圍）

練習用自己的話回答，最好能指到 repo 裡對應的程式碼。

1. 不用框架，怎麼實作一個 tool-calling agent？迴圈何時停止？如何避免無限迴圈？
2. 工具執行失敗時你怎麼處理？為什麼要把錯誤回給模型而不是直接丟例外？
3. 什麼情況用固定工作流，什麼情況用自主 Agent？
4. 上下文快滿了怎麼辦？壓縮時要保留什麼？為什麼不能拆開 tool call 和結果？
5. Prompt caching 對 Agent 架構有什麼影響？哪些東西不應該每輪變動？
6. 怎麼設計長期記憶？如何避免記憶被覆寫或遺失？隱私怎麼處理？
7. 一般 RAG 和 Agentic RAG 的差別？什麼時候不需要 Agentic？
8. BM25 和向量檢索各自擅長什麼？混合檢索怎麼合併分數？
9. 一個好的工具描述長什麼樣？模型一直選錯工具時你會先檢查什麼？
10. MCP 解決了什麼問題？它和直接寫 function calling 有什麼不同？

## Step 1 完成標準

- [ ] `pytest` 全部通過，五個 Lab 都用真模型跑過一次
- [ ] 練習至少完成 8 題，程式碼 commit 到自己的分支
- [ ] 10 題面試題都能用 2 分鐘講清楚
- [ ] 能不看程式碼，在白板畫出 agent loop 與訊息列表的變化
