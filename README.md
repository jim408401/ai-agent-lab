# AI Agent Lab

從零實作 AI Agent 的學習與作品集專案。依照《AI Agents in Depth》的章節，不依賴 LangChain 等框架，自己寫出 agent loop、上下文工程、記憶、RAG、MCP、評估與後訓練實驗。

A hands-on lab for AI agent engineering: a framework-free agent loop, context engineering (status bar, compression), long-term memory, hybrid / agentic RAG and MCP, followed by evaluation and post-training experiments.

## 學習路線（8 週）

| 步驟 | 週次 | 教材章節 | 內容 | 狀態 |
|---|---|---|---|---|
| [Step 1 手寫 Agent 核心](docs/step1/README.md) | 1 到 3 | 1 到 4 | Agent loop、tool calling、狀態列、壓縮、記憶、Agentic RAG、MCP | 進行中 |
| Step 2 進階與評估 | 4 到 6 | 5 到 7 | Coding Agent、非同步與 Computer Use、評估流程與可觀測性 | 未開始 |
| Step 3 後訓練實驗 | 7 | 8 | 小模型 SFT 與 RL（GRPO），用 Step 2 的評估比較前後 | 未開始 |
| Step 4 作品集與求職 | 8 | 全部 | 主打作品整合、履歷、面試準備 | 未開始 |

## 專案結構

```
agentlab/            可重用的核心套件（後面每個 Step 都會沿用並擴充）
  agent.py           從零寫的 agent loop（ReAct）
  tools.py           函式 → JSON Schema 工具、錯誤回饋、輸出截斷
  context.py         Agent 狀態列（StatusBar）、上下文壓縮（Compressor）
  memory.py          長期使用者記憶（以 key 更新、變更日誌）
  rag.py             分塊、BM25（支援中文）、向量檢索、RRF 混合、Agentic RAG 工具
  mcp_bridge.py      把任何 MCP server 的工具接進 Agent
  testing.py         假模型，讓測試不需要 API key
mcp_servers/         自己寫的 MCP server（知識庫）
labs/step1/          Step 1 的五個實驗
labs/data/kb/        示範知識庫（虛構商店的商品與退貨政策）
docs/step1/          Step 1 學習指南：章節重點、練習、面試題
tests/               單元測試與每個 Lab 的冒煙測試
```

## 快速開始

```bash
python3 -m venv .venv && source .venv/bin/activate   # 需要 Python 3.10+
python -m pip install -e ".[dev]"                    # 必須先安裝本專案
cp .env.example .env        # 填入模型設定，支援任何 OpenAI 相容服務（含 Ollama）
python -m pytest            # 不需要 API key
python labs/step1/01_agent_loop.py
```

安裝細節、Ollama 設定與常見錯誤請見 [Step 1 學習指南](docs/step1/README.md#環境設定)。

## Step 1 實驗

| Lab | 主題 | 教材 |
|---|---|---|
| `01_agent_loop.py` | 從零寫 agent loop 與 tool calling | 1.1、2.2 |
| `02_context.py` | 狀態列對照實驗、長任務壓縮 | 2.6、2.7 |
| `03_memory.py` | 跨會話長期記憶 | 3.1 |
| `04_agentic_rag.py` | 一般 RAG vs Agentic RAG（多跳問題） | 3.2、3.3 |
| `05_mcp_agent.py` | 自己寫 MCP server 並透過 MCP 呼叫 | 4.3 |
