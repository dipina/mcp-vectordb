"""Minimal MCP client that exercises every primitive of the Book Catalog server.

Usage::

    python client.py                               # spawn server.py over stdio
    python client.py --url http://localhost:8000/mcp   # connect over HTTP
    python client.py --url http://localhost:8000/mcp --api-key KEY   # server with MCP_AUTH=apikey

The client does what a host application (Claude Desktop, VS Code, an agent)
does behind the scenes: discover capabilities, call tools, read resources and
fetch prompts.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client


def section(title: str) -> None:
    """Print a visual separator.

    Args:
        title: Heading to display.
    """
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


async def run(target: StdioServerParameters | str, token: str | None = None) -> None:
    """Connect to the server and walk through its capabilities.

    Args:
        target: Stdio launch parameters or a Streamable HTTP URL.
        token: Bearer token (API key or OAuth access token) for protected HTTP servers.
    """
    async with AsyncExitStack() as stack:
        server: Any = target
        if isinstance(target, str) and token:
            # A plain URL string works for open servers; for protected ones we pass
            # our own HTTP client carrying the Authorization header.
            http = await stack.enter_async_context(
                create_mcp_http_client(headers={"Authorization": f"Bearer {token}"}))
            server = streamable_http_client(target, http_client=http)
        client = await stack.enter_async_context(Client(server))
        section("Server")
        info = client.server_info
        print(f"{info.name} v{info.version}  (protocol {client.protocol_version})")

        section("Tools")
        for tool in (await client.list_tools()).tools:
            print(f"- {tool.name}: {(tool.description or '').splitlines()[0]}")

        section("Call search_books('semantic web')")
        result = await client.call_tool("search_books", {"query": "semantic web"})
        for book in (result.structured_content or {}).get("result", []):
            print(f"- [{book['id']}] {book['title']} ({book['year']})")

        section("Call catalog_stats()")
        stats = await client.call_tool("catalog_stats", {})
        print(stats.structured_content)

        section("Resources and templates")
        for res in (await client.list_resources()).resources:
            print(f"- {res.uri}  ({res.mime_type})")
        for tpl in (await client.list_resource_templates()).resource_templates:
            print(f"- {tpl.uri_template}  (template)")

        section("Read books://b5")
        content = await client.read_resource("books://b5")
        print(content.contents[0].text)

        section("Prompt recommend_reading")
        prompt = await client.get_prompt("recommend_reading", {"topic": "rdf", "level": "beginner"})
        print(prompt.messages[0].content.text)


def main() -> None:
    """Choose transport from the command line and run the demo."""
    parser = argparse.ArgumentParser(description="Book Catalog MCP demo client")
    parser.add_argument("--url", help="Streamable HTTP endpoint, e.g. http://localhost:8000/mcp")
    parser.add_argument("--api-key", default=os.environ.get("MCP_API_KEY"),
                        help="Bearer token for protected servers (default: $MCP_API_KEY)")
    args = parser.parse_args()
    target: StdioServerParameters | str = args.url or StdioServerParameters(
        command=sys.executable, args=[str(Path(__file__).with_name("server.py"))]
    )
    try:
        asyncio.run(run(target, args.api_key))
    except BaseException as exc:  # anyio wraps transport errors in ExceptionGroups
        leaves = [exc]
        while any(isinstance(e, BaseExceptionGroup) for e in leaves):
            leaves = [x for e in leaves for x in (e.exceptions if isinstance(e, BaseExceptionGroup) else [e])]
        mcp_errors = [e for e in leaves if type(e).__name__ == "MCPError"]
        if mcp_errors:
            sys.exit(f"MCP error: {mcp_errors[0]}")
        raise


if __name__ == "__main__":
    main()
