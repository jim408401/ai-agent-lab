"""A small MCP server exposing the lab knowledge base (book ch.4.3).

Run it standalone (stdio transport):
    python mcp_servers/kb_server.py

Any MCP client can use it: our own Agent (labs/step1/05_mcp_agent.py),
Claude Desktop, Claude Code, Cursor, ... For example, in Claude Code:
    claude mcp add lab-kb -- python /abs/path/to/mcp_servers/kb_server.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from agentlab.rag import KnowledgeBase  # noqa: E402

KB_DIR = ROOT / "labs" / "data" / "kb"


def build_server(kb_dir: Path = KB_DIR) -> MCPServer:
    kb = KnowledgeBase.from_dir(kb_dir)
    server = MCPServer("lab-knowledge-base")

    @server.tool()
    def search_knowledge_base(query: str, k: int = 4) -> list[dict]:
        """Search the store knowledge base (products, return policy, warranty).
        Returns passages with a `source` id to cite. Search again with more specific
        terms (e.g. a product category found in earlier results) if needed.

        Args:
            query: Keywords or a question, e.g. "AX-200 類別".
            k: Number of passages (1-8).
        """
        hits = kb.search(query, k=max(1, min(8, k)))
        return [{"source": c.id, "doc": c.doc, "section": c.heading, "text": c.text} for c in hits]

    @server.tool()
    def list_documents() -> list[str]:
        """List the names of all documents in the knowledge base."""
        return sorted({c.doc for c in kb.chunks})

    @server.tool()
    def read_document(doc: str) -> str:
        """Read one whole document by name (from list_documents or search results).

        Args:
            doc: Document name, e.g. "return_policy".
        """
        return kb.get_document(doc)

    return server


if __name__ == "__main__":
    build_server().run()  # stdio by default
