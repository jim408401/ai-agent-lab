"""Lab 05 · 自己寫 MCP Server，讓 Agent 透過 MCP 使用工具（教材 4.3）

執行：
    python labs/step1/05_mcp_agent.py
    python labs/step1/05_mcp_agent.py "保固怎麼送修？"

流程：
  1) 以子行程啟動 mcp_servers/kb_server.py（stdio transport）
  2) tools/list 取得工具清單與 JSON Schema，轉成我們 Agent 的工具
  3) Agent 照常跑 ReAct loop，工具呼叫經 MCP 的 tools/call 送到 server

同一個 server 也能直接接到 Claude Code / Claude Desktop / Cursor，見 docs/step1/README.md。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Let the lab run even before `pip install -e .`: put the repo root on sys.path.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import sys
from pathlib import Path

from mcp.client.stdio import StdioServerParameters

from agentlab import Agent, print_events
from agentlab.llm import default_model, make_client
from agentlab.mcp_bridge import MCPToolset

SERVER = Path(__file__).resolve().parent.parent.parent / "mcp_servers" / "kb_server.py"
DEFAULT_Q = "我想買一個行動電源，退貨時要注意什麼？保固多久？"


def main(client=None, model=None, argv=None, server=None):
    argv = sys.argv[1:] if argv is None else argv
    client, model = client or make_client(), model or default_model()
    server = server or StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    with MCPToolset(server) as mcp:
        print("MCP 工具：", [t.name for t in mcp.tools])
        agent = Agent(client, model, tools=mcp.registry(), on_event=print_events,
                      system_prompt="你是晴光 3C 客服，用繁體中文回答，只根據知識庫並標註出處。")
        return agent.run(argv[0] if argv else DEFAULT_Q)


if __name__ == "__main__":
    main()
