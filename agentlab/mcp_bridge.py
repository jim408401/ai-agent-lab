"""Use tools from any MCP server inside our (synchronous) Agent (book ch.4.3).

MCP standardises tool discovery (`tools/list`) and invocation (`tools/call`),
so one bridge works for every MCP server: our own knowledge-base server,
a filesystem server, GitHub, etc.

The MCP Python SDK is async and its sessions must be opened and closed in
the SAME task, so the bridge runs one long-lived coroutine on a background
thread and forwards calls to it through a queue.

    params = StdioServerParameters(command="python", args=["mcp_servers/kb_server.py"])
    with MCPToolset(params) as mcp:
        agent = Agent(client, model, tools=mcp.registry())

Written for the `mcp` 2.x SDK (`mcp.client.Client`). Many tutorials still show
the 1.x API (`FastMCP`, `ClientSession` + `stdio_client`); the ideas are the same.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import threading
from typing import Any

from .tools import Tool, ToolRegistry


class MCPToolset:
    def __init__(self, server: Any, prefix: str = "", timeout: float = 60.0):
        """`server` is anything `mcp.client.Client` accepts: StdioServerParameters,
        a streamable-HTTP URL, or an in-process MCPServer (handy in tests)."""
        self.server = server
        self.prefix = prefix
        self.timeout = timeout
        self.tools: list = []
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue | None = None
        self._thread: threading.Thread | None = None

    # ---- lifecycle -------------------------------------------------------
    def __enter__(self) -> "MCPToolset":
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True)
        self._thread.start()
        if not self._ready.wait(self.timeout):
            raise TimeoutError("MCP server did not start in time")
        if self._error:
            raise RuntimeError(f"Could not connect to MCP server: {self._error}") from self._error
        return self

    def __exit__(self, *exc) -> None:
        if self._loop and self._queue:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
        if self._thread:
            self._thread.join(timeout=10)

    async def _main(self) -> None:
        from mcp.client import Client
        from mcp.client.stdio import StdioServerParameters, stdio_client

        server = self.server
        if isinstance(server, StdioServerParameters):
            # Send the server's stderr to the real terminal: a replaced sys.stderr
            # (Jupyter, pytest capture) has no fileno() and the spawn would fail.
            errlog = sys.stderr if _has_fileno(sys.stderr) else sys.__stderr__
            server = stdio_client(server, errlog=errlog)

        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        try:
            async with Client(server) as client:
                self.tools = (await client.list_tools()).tools
                self._ready.set()
                while True:
                    item = await self._queue.get()
                    if item is None:
                        break
                    name, args, fut = item
                    try:
                        fut.set_result(await client.call_tool(name, args))
                    except Exception as e:  # noqa: BLE001
                        fut.set_exception(e)
        except BaseException as e:  # noqa: BLE001
            self._error = e
            self._ready.set()

    # ---- calls -----------------------------------------------------------
    def call(self, name: str, arguments: dict) -> str:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (name, arguments, fut))
        result = fut.result(timeout=self.timeout)
        if result.structured_content is not None:
            text = json.dumps(result.structured_content, ensure_ascii=False)
        else:
            text = "\n".join(getattr(c, "text", str(c)) for c in result.content)
        if result.is_error:
            return json.dumps({"error": {"type": "MCPToolError", "message": text}}, ensure_ascii=False)
        return text

    def registry(self) -> ToolRegistry:
        """Expose every MCP tool as a local Tool, schema passed through unchanged."""
        reg = ToolRegistry()
        for t in self.tools:
            reg.register(
                Tool(
                    name=self.prefix + t.name,
                    description=t.description or "",
                    parameters=t.input_schema or {"type": "object", "properties": {}},
                    fn=(lambda _n=t.name, **kw: self.call(_n, kw)),
                )
            )
        return reg


def _has_fileno(stream) -> bool:
    try:
        stream.fileno()
        return True
    except Exception:  # noqa: BLE001
        return False
