"""Where the books come from: the Book Catalog MCP server, or its JSON file.

The catalog (``../mcp-example``) owns the books; this example only indexes them.
Two ways to read it:

* **Through MCP** (when ``CATALOG_MCP_URL`` is set, e.g. ``http://localhost:8000/mcp``):
  read the catalog server's resource ``catalog://books``. The search side is then an
  MCP *client* of the catalog, so it sees books added with ``add_book`` even when the
  two servers run on different machines or containers.
* **From the file** ``../mcp-example/books.json`` (or ``BOOKS_FILE``): no server needed.

If the MCP read fails, the file is used and the returned description says so.
"""

from __future__ import annotations

import json
import os
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import anyio

HERE = Path(__file__).resolve().parent
DEFAULT_BOOKS_FILE = HERE.parent / "mcp-example" / "books.json"


def books_file() -> Path:
    """Path of the catalog's JSON file.

    Returns:
        ``BOOKS_FILE`` if set, else ``../mcp-example/books.json``.
    """
    return Path(os.environ.get("BOOKS_FILE", DEFAULT_BOOKS_FILE))


def read_books_file(path: Path | None = None) -> list[dict[str, Any]]:
    """Read the catalog's JSON array of books.

    Args:
        path: File to read (defaults to ``books_file()``).

    Returns:
        The books as dictionaries.
    """
    return json.loads((path or books_file()).read_text(encoding="utf-8"))


async def fetch_books_via_mcp(target: Any, token: str | None = None) -> list[dict[str, Any]]:
    """Read the ``catalog://books`` resource from the Book Catalog MCP server.

    Args:
        target: Streamable HTTP endpoint, e.g. ``http://localhost:8000/mcp``, or an
            ``MCPServer`` object for an in-memory session (used by the tests).
        token: Optional bearer token (the catalog's API key, if it requires one).

    Returns:
        The books as dictionaries.
    """
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client

    async with AsyncExitStack() as stack:
        if isinstance(target, str) and token:  # protected server: HTTP client carrying the header
            http = await stack.enter_async_context(
                create_mcp_http_client(headers={"Authorization": f"Bearer {token}"}))
            target = streamable_http_client(target, http_client=http)
        client = await stack.enter_async_context(Client(target))
        result = await client.read_resource("catalog://books")
    return json.loads(result.contents[0].text)


async def load_books(url: str | None = None, attempts: int = 3) -> tuple[list[dict[str, Any]], str]:
    """Get the current catalog, preferring the MCP server over the file.

    Args:
        url: Catalog MCP endpoint; defaults to ``CATALOG_MCP_URL`` (unset = use the file).
        attempts: Connection attempts before falling back (the catalog may still be starting).

    Returns:
        The books and a human-readable description of where they came from.
    """
    url = url if url is not None else os.environ.get("CATALOG_MCP_URL", "")
    note = ""
    if url:
        token = os.environ.get("CATALOG_MCP_API_KEY") or None
        for attempt in range(1, attempts + 1):
            try:
                return await fetch_books_via_mcp(url, token), f"MCP resource catalog://books at {url}"
            except Exception as exc:  # noqa: BLE001 - fall back to the file below
                while isinstance(exc, BaseExceptionGroup) and exc.exceptions:  # anyio wraps errors
                    exc = exc.exceptions[0]
                note = f" (MCP server at {url} not reachable: {type(exc).__name__})"
                if attempt < attempts:
                    await anyio.sleep(2)
    path = books_file()
    return read_books_file(path), f"file {path}{note}"
