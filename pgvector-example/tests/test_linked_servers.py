"""The two MCP servers working together, in-memory: add_book → reindex via MCP → semantic_search."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from catalog import fetch_books_via_mcp
from ingest import index_books

MCP_EXAMPLE = Path(__file__).resolve().parents[2] / "mcp-example"


@pytest.fixture()
def catalog_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The real Book Catalog MCP server, writing to a temporary copy of books.json."""
    data = tmp_path / "books.json"
    shutil.copy(MCP_EXAMPLE / "books.json", data)
    monkeypatch.syspath_prepend(str(MCP_EXAMPLE))
    sys.modules.pop("server", None)
    import server

    monkeypatch.setattr(server, "DATA_FILE", data)
    return server.build_server()


@pytest.mark.anyio
async def test_book_added_in_catalog_becomes_semantically_searchable(catalog_server) -> None:
    from mcp import Client

    import mcp_search_server

    new_book = {"title": "Web Accessibility Cookbook", "author": "Manuel Matuzović", "year": 2024,
                "topics": ["accessibility", "html"],
                "description": "Building pages that screen-reader and keyboard users can use."}
    async with Client(catalog_server) as catalog:                          # MCP server 1
        added = await catalog.call_tool("add_book", new_book)
    book_id = added.structured_content["id"]

    index_books(await fetch_books_via_mcp(catalog_server))                # reindex, reading via MCP

    async with Client(mcp_search_server.mcp) as search:                    # MCP server 2
        result = await search.call_tool("semantic_search", {"query": "screen reader keyboard users", "k": 1})
    top = result.structured_content["result"][0]
    assert top["id"] == book_id and top["uri"] == f"books://{book_id}"

    async with Client(catalog_server) as catalog:                          # follow the link back
        resource = await catalog.read_resource(top["uri"])
    assert json.loads(resource.contents[0].text)["title"] == new_book["title"]
