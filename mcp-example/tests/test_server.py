"""In-memory tests: the SDK client talks to the server object directly (no I/O)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the server at a temporary copy of the catalog so tests don't mutate it."""
    data = tmp_path / "books.json"
    shutil.copy(ROOT / "books.json", data)
    import server as srv

    monkeypatch.setattr(srv, "DATA_FILE", data)
    return srv.mcp


@pytest.mark.anyio
async def test_lists_three_tools(server) -> None:
    from mcp import Client

    async with Client(server) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert names == {"search_books", "add_book", "catalog_stats"}


@pytest.mark.anyio
async def test_search_and_add(server) -> None:
    from mcp import Client

    async with Client(server) as client:
        found = await client.call_tool("search_books", {"query": "sparql"})
        assert found.structured_content["result"][0]["id"] == "b3"

        added = await client.call_tool(
            "add_book", {"title": "Web Accessibility Cookbook", "author": "Manuel Matuzović",
                         "year": 2024, "topics": ["Accessibility", "HTML"],
                         "description": "Recipes for building web pages everyone can use."})
        assert added.structured_content["topics"] == ["accessibility", "html"]
        assert added.structured_content["id"] == "b18"
        assert added.structured_content["description"].startswith("Recipes")

        dup = await client.call_tool(
            "add_book", {"title": "Learning SPARQL", "author": "x", "year": 2000})
        assert dup.is_error
        assert "already in the catalog" in dup.content[0].text   # ToolError: message reaches the model


@pytest.mark.anyio
async def test_resource_template_and_prompt(server) -> None:
    from mcp import Client

    async with Client(server) as client:
        res = await client.read_resource("books://b1")
        assert "Linked Data" in res.contents[0].text
        prompt = await client.get_prompt("recommend_reading", {"topic": "gnn"})
        assert "gnn" in prompt.messages[0].content.text


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"
