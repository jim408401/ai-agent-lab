import json
import sys
from pathlib import Path

from agentlab import Agent
from agentlab.mcp_bridge import MCPToolset
from agentlab.testing import FakeLLM, tool_call

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mcp_servers"))
from kb_server import build_server  # noqa: E402


def test_mcp_tools_are_discovered_and_callable_in_process():
    with MCPToolset(build_server()) as mcp:
        reg = mcp.registry()
        assert set(reg.names) == {"search_knowledge_base", "list_documents", "read_document"}
        docs = json.loads(reg.execute("list_documents", {}))
        assert "return_policy" in json.dumps(docs)
        llm = FakeLLM([tool_call("search_knowledge_base", {"query": "AX-200 類別"}), "AX-200 是入耳式音訊產品"])
        res = Agent(llm, "fake", tools=reg).run("AX-200 是什麼類別？")
        assert "入耳式" in res.tool_calls[0]["result"]


def test_mcp_over_stdio():
    from mcp.client.stdio import StdioServerParameters

    server = Path(__file__).resolve().parent.parent / "mcp_servers" / "kb_server.py"
    with MCPToolset(StdioServerParameters(command=sys.executable, args=[str(server)])) as mcp:
        out = mcp.registry().execute("read_document", {"doc": "warranty"})
        assert "保固" in out
        err = mcp.registry().execute("read_document", {"doc": "nope"})
        assert "error" in err.lower()
