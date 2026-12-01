"""A small bridge from MCP servers to LangChain: tools, resources and prompts.

It replaces the ``langchain-mcp-adapters`` package, which still requires the old
MCP SDK 1.x, so the whole repository can use the current SDK (``mcp`` 2.x) in a
single virtualenv. It is also a compact illustration of what any MCP host does:

1. ``tools/list`` on every server → one LangChain ``StructuredTool`` per MCP tool.
   The MCP tool's JSON Schema becomes the tool's ``args_schema``, which is exactly
   what the LLM sees as function-calling parameters.
2. When the LLM calls a tool → ``tools/call`` on the server that owns it; the
   result's text content goes back to the LLM as the ``ToolMessage``.
3. Resources (``resources/read``) and prompts (``prompts/get``) are fetched on demand.

Each operation opens a short session (``initialize`` … close), so tools stay valid
however long the agent lives and no connection has to be managed by the caller.
"""

from __future__ import annotations

import sys
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException

from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client


@dataclass
class Connection:
    """How to reach one MCP server.

    Attributes:
        target: A Streamable HTTP URL, ``StdioServerParameters`` (launch a subprocess)
            or an ``MCPServer`` object (in-memory, for tests).
        token: Optional bearer token sent as ``Authorization`` (HTTP only).
        optional: If True, an unreachable server is skipped with a warning instead
            of stopping the agent.
    """

    target: Any
    token: str | None = None
    optional: bool = False


@asynccontextmanager
async def open_session(conn: Connection) -> AsyncIterator[Client]:
    """Open an initialised MCP client session.

    Args:
        conn: Connection settings.

    Yields:
        A connected ``mcp.Client``.
    """
    async with AsyncExitStack() as stack:
        target = conn.target
        if isinstance(target, str) and conn.token:  # protected HTTP server
            http = await stack.enter_async_context(
                create_mcp_http_client(headers={"Authorization": f"Bearer {conn.token}"}))
            target = streamable_http_client(target, http_client=http)
        yield await stack.enter_async_context(Client(target))


def result_text(result: Any) -> str:
    """Join the text blocks of an MCP ``CallToolResult``.

    Args:
        result: The tool result.

    Returns:
        Its text content (the SDK serialises structured output there too).
    """
    return "\n".join(getattr(block, "text", str(block)) for block in result.content)


def to_langchain_tool(server: str, conn: Connection, tool: Any, name: str | None = None) -> BaseTool:
    """Wrap one MCP tool as a LangChain tool.

    Args:
        server: Name of the server that owns the tool.
        conn: How to reach that server.
        tool: The ``mcp.types.Tool`` from ``tools/list``.
        name: Name to expose (differs from ``tool.name`` only on clashes).

    Returns:
        A ``StructuredTool`` whose metadata carries the MCP annotations.
    """
    async def call(**arguments: Any) -> str:
        async with open_session(conn) as client:
            result = await client.call_tool(tool.name, arguments)
        if result.is_error:
            raise ToolException(result_text(result))  # shown to the LLM, which can recover
        return result_text(result)

    hints = tool.annotations
    return StructuredTool(
        name=name or tool.name,
        description=tool.description or tool.title or tool.name,
        args_schema=tool.input_schema,             # JSON Schema straight from the server
        coroutine=call,
        handle_tool_error=True,
        metadata={"mcp_server": server,
                  "readOnlyHint": bool(hints and hints.read_only_hint),
                  "idempotentHint": bool(hints and hints.idempotent_hint)},
    )


class MCPServers:
    """Several MCP servers seen as one toolbox, like a host such as Claude Desktop."""

    def __init__(self, connections: dict[str, Connection]) -> None:
        """Store the connection settings.

        Args:
            connections: Server name → connection.
        """
        self.connections = connections

    async def get_tools(self) -> list[BaseTool]:
        """List the tools of every server and convert them.

        Returns:
            LangChain tools. On a name clash the later tool is prefixed with its server.

        Raises:
            BaseException: Connection errors of required (non-optional) servers.
        """
        tools: list[BaseTool] = []
        for server, conn in self.connections.items():
            try:
                async with open_session(conn) as client:
                    listed = (await client.list_tools()).tools
            except BaseException as exc:  # noqa: BLE001 - optional servers degrade gracefully
                if not conn.optional:
                    raise
                print(f"[mcp] '{server}' not reachable ({type(exc).__name__}); its tools are unavailable.",
                      file=sys.stderr)
                continue
            taken = {t.name for t in tools}
            tools += [to_langchain_tool(server, conn, t, f"{server}_{t.name}" if t.name in taken else None)
                      for t in listed]
        return tools

    async def read_resource(self, server: str, uri: str) -> str:
        """Read a text resource.

        Args:
            server: Server name.
            uri: Resource URI, e.g. ``catalog://books``.

        Returns:
            The resource text.
        """
        async with open_session(self.connections[server]) as client:
            result = await client.read_resource(uri)
        return result.contents[0].text

    async def get_prompt(self, server: str, name: str, arguments: dict[str, str]) -> list[BaseMessage]:
        """Render a server prompt as LangChain messages.

        Args:
            server: Server name.
            name: Prompt name.
            arguments: Prompt arguments.

        Returns:
            Human/AI messages ready to send to the model.
        """
        async with open_session(self.connections[server]) as client:
            result = await client.get_prompt(name, arguments)
        return [(HumanMessage if m.role == "user" else AIMessage)(content=getattr(m.content, "text", ""))
                for m in result.messages]
