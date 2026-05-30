"""Action layer — execute decisions via the MCP server.

Owns the MCP client session: spawns mcp_server.py over stdio, exposes its tools
in the gateway's ToolDef shape, and runs tool calls. Use as an async context
manager so the subprocess starts once per run and is torn down automatically:

    async with Action() as action:
        tools = await action.list_tools()
        result = await action.execute(tool_call)
"""
from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .schemas import ToolCall, ToolResult

GATEWAY_DIR = Path(__file__).resolve().parent.parent  # llm_gatewayV3/

# Tool output at or above this BYTE size is stashed as an artifact instead of
# inlined, so big blobs don't bloat history/prompts. Below it, inline whole.
ARTIFACT_THRESHOLD = 20 * 1024  # 20 KB


def _extract_text(res) -> str:
    parts = [getattr(c, "text", None) for c in (getattr(res, "content", None) or [])]
    parts = [p for p in parts if p]
    if parts:
        return "\n".join(parts)
    return str(getattr(res, "structuredContent", "") or "")


class Action:
    def __init__(self, artifacts=None, errlog_path: str | None = None,
                 server_script: str = "mcp_server.py"):
        # Reuse the current interpreter (the uv venv python) to run the server
        # in the gateway dir, so it finds .env, sandbox/, and all deps.
        self.params = StdioServerParameters(
            command=sys.executable,
            args=[server_script],
            cwd=str(GATEWAY_DIR),
        )
        self.artifacts = artifacts        # ArtifactStore | None — where large outputs go
        self.errlog_path = errlog_path    # where to send the server's stderr (None → devnull)
        self._stack = AsyncExitStack()
        self._errlog = None
        self.session = None

    async def __aenter__(self) -> "Action":
        # Send the MCP server's stderr (its INFO logs + crawl4ai banners) to a log
        # file / devnull so it doesn't pollute the agent's clean console output.
        self._errlog = open(self.errlog_path or os.devnull, "w")
        # AsyncExitStack enters/exits the nested MCP contexts in the same task and
        # unwinds them in reverse order — avoids the anyio "cancel scope in a
        # different task" error that hand-rolled __aenter__/__aexit__ hit.
        read, write = await self._stack.enter_async_context(
            stdio_client(self.params, errlog=self._errlog))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()
        if self._errlog:
            self._errlog.close()

    async def list_tools(self) -> list[dict]:
        """MCP tools in the gateway's ToolDef shape: {name, description, input_schema}."""
        resp = await self.session.list_tools()
        return [
            {"name": t.name, "description": t.description or "", "input_schema": t.inputSchema}
            for t in resp.tools
        ]

    async def execute(self, tool_call: ToolCall) -> ToolResult:
        try:
            res = await self.session.call_tool(tool_call.name, tool_call.args)
            text = _extract_text(res)
            if getattr(res, "isError", False):
                return ToolResult(ok=False, descriptor=text[:500], error=text)

            # >= 20 KB → stash full bytes as an artifact, return id + preview.
            # Below threshold → inline it WHOLE, never truncated.
            size = len(text.encode("utf-8"))
            if self.artifacts is not None and size >= ARTIFACT_THRESHOLD:
                aid = self.artifacts.put(text, summary=text[:200])
                descriptor = f"[artifact {aid}] {size} bytes; preview: {text[:200]!r}"
                return ToolResult(ok=True, descriptor=descriptor, artifact_id=aid)

            return ToolResult(ok=True, descriptor=text)
        except Exception as e:  # tool blew up / bad args / transport error
            return ToolResult(ok=False, error=f"{type(e).__name__}: {e}")
