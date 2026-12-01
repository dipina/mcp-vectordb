"""End-to-end smoke test of the running stack: every part, one command, ✔ or ✘ per check.

It talks to the *running* services (unlike pytest, which starts its own in-memory servers):

    python smoke_test.py                    # services on localhost (hybrid or Docker with published ports)
    python smoke_test.py --write            # also add a test book, reindex and find it (changes the catalog!)
    docker compose run --rm cli smoke_test.py --docker      # from inside the Docker network

Checks, in order: the Book Catalog HTTP server, its MCP primitives and its REST API, the
book-search MCP server (and the link back to the catalog) and its REST API, the separate
REST facade and search page, and the PostgreSQL/pgvector index. Exit code 0 means
everything passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable

import anyio
import httpx

from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

LOCAL = {"catalog": "http://localhost:8000", "search": "http://localhost:8001/mcp",
         "rest": "http://localhost:8002", "db": "postgresql://rag:rag@localhost:5432/rag"}
DOCKER = {"catalog": "http://book-catalog:8000", "search": "http://pgvector-search:8001/mcp",
          "rest": "http://rest-api:8002", "db": "postgresql://rag:rag@db:5432/rag"}

results: list[bool] = []


def report(ok: bool, name: str, detail: str = "") -> bool:
    """Print one check result and remember it.

    Args:
        ok: Whether the check passed.
        name: What was checked.
        detail: Extra information (shown for both outcomes).

    Returns:
        ``ok``, so calls can be chained.
    """
    results.append(ok)
    print(f"  {'✔' if ok else '✘'} {name}" + (f"  — {detail}" if detail else ""))
    return ok


async def check(name: str, fn: Callable[[], Awaitable[str]]) -> None:
    """Run one check; an exception or AssertionError marks it as failed.

    Args:
        name: What is checked.
        fn: Coroutine returning a short detail string on success.
    """
    try:
        report(True, name, await fn())
    except Exception as exc:  # noqa: BLE001 - report every failure and carry on
        while isinstance(exc, BaseExceptionGroup) and exc.exceptions:  # anyio wraps errors
            exc = exc.exceptions[0]
        report(False, name, f"{type(exc).__name__}: {exc}"[:300])


@asynccontextmanager
async def session(url: str, token: str | None = None) -> AsyncIterator[Client]:
    """Open an MCP session over Streamable HTTP, with an optional bearer token.

    Args:
        url: MCP endpoint.
        token: API key or OAuth token, if the server requires one.

    Yields:
        A connected client.
    """
    async with AsyncExitStack() as stack:
        target: Any = url
        if token:
            http = await stack.enter_async_context(
                create_mcp_http_client(headers={"Authorization": f"Bearer {token}"}))
            target = streamable_http_client(url, http_client=http)
        yield await stack.enter_async_context(Client(target))


def structured(result: Any) -> Any:
    """Structured output of a tool call, failing loudly on tool errors.

    Args:
        result: ``CallToolResult``.

    Returns:
        ``structuredContent`` (lists are unwrapped from ``{"result": [...]}``).

    Raises:
        AssertionError: If the tool reported an error.
    """
    assert not result.is_error, result.content[0].text if result.content else "tool error"
    data = result.structured_content or {}
    return data.get("result", data) if isinstance(data, dict) else data


async def main(args: argparse.Namespace) -> int:  # noqa: C901 - a flat list of checks reads best
    """Run all checks.

    Args:
        args: Parsed command-line options.

    Returns:
        Process exit code.
    """
    urls = DOCKER if args.docker else LOCAL
    catalog_http = args.catalog_url or urls["catalog"]
    catalog_mcp = f"{catalog_http}/mcp"
    search_mcp = args.search_url or urls["search"]
    rest = args.rest_url or urls["rest"]
    db_url = args.database_url or (os.environ.get("DATABASE_URL") if args.docker else None) or urls["db"]
    token = os.environ.get("CATALOG_MCP_API_KEY") or os.environ.get("MCP_API_KEY") or None
    query = "SPARQL query language for RDF graphs"
    catalog_ids: set[str] = set()
    http = httpx.AsyncClient(timeout=30)

    print(f"\n1. Book Catalog MCP server  ({catalog_mcp})")

    async def health() -> str:
        r = await http.get(f"{catalog_http}/healthz")
        assert r.status_code == 200, f"HTTP {r.status_code}"
        page = await http.get(f"{catalog_http}/")
        assert page.status_code == 200, f"web client: HTTP {page.status_code}"
        return "/healthz and the web client answer"

    async def catalog_primitives() -> str:
        async with session(catalog_mcp, token) as c:
            info = f"{c.server_info.name} v{c.server_info.version}, protocol {c.protocol_version}"
            tools = {t.name for t in (await c.list_tools()).tools}
            assert {"search_books", "catalog_stats"} <= tools, f"tools: {sorted(tools)}"
            hits = structured(await c.call_tool("search_books", {"query": "sparql"}))
            assert hits and hits[0]["id"] == "b3", f"search_books('sparql') -> {hits[:1]}"
            stats = structured(await c.call_tool("catalog_stats", {}))
            books = json.loads((await c.read_resource("catalog://books")).contents[0].text)
            catalog_ids.update(b["id"] for b in books)
            assert stats["total_books"] == len(books), "catalog_stats disagrees with catalog://books"
            book = json.loads((await c.read_resource("books://b3")).contents[0].text)
            assert book["title"] == "Learning SPARQL"
            prompt = await c.get_prompt("recommend_reading", {"topic": "rdf"})
            assert "rdf" in prompt.messages[0].content.text
        return f"{info}; tools {sorted(tools)}; {len(books)} books; resource + prompt OK"

    async def catalog_rest() -> str:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        spec = await http.get(f"{catalog_http}/api/openapi.json")
        assert spec.status_code == 200, f"/api/openapi.json: HTTP {spec.status_code}"
        docs = await http.get(f"{catalog_http}/api/docs")
        assert "swagger-ui" in docs.text, "Swagger UI not served at /api/docs"
        book = await http.get(f"{catalog_http}/api/books/b3", headers=headers)
        assert book.status_code == 200, f"GET /api/books/b3: HTTP {book.status_code}: {book.text[:200]}"
        stats = (await http.get(f"{catalog_http}/api/stats", headers=headers)).json()
        if catalog_ids:
            assert stats["total_books"] == len(catalog_ids), "REST and MCP disagree on the book count"
        return f"{len(spec.json()['paths'])} paths in the spec; /api/books/b3 → {book.json()['title']}"

    await check("HTTP server is up", health)
    await check("tools, resources and prompt work", catalog_primitives)
    await check("REST API (/api) and Swagger UI (/api/docs)", catalog_rest)

    print(f"\n2. Book-search MCP server  ({search_mcp})")
    first_uri: dict[str, str] = {}

    async def search_server() -> str:
        async with session(search_mcp) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            assert tools == {"semantic_search", "reindex"}, f"tools: {sorted(tools)}"
            hits = structured(await c.call_tool("semantic_search", {"query": query, "k": 3}))
        assert len(hits) == 3, f"{len(hits)} results"
        assert all(h["uri"] == f"books://{h['id']}" for h in hits), "results lack catalog links"
        assert "b3" in [h["id"] for h in hits], f"Learning SPARQL not in top 3: {[h['title'] for h in hits]}"
        first_uri["uri"] = hits[0]["uri"]
        return " · ".join(f"{h['title']} ({h['similarity']:.2f})" for h in hits)

    async def follow_link() -> str:
        async with session(catalog_mcp, token) as c:
            book = json.loads((await c.read_resource(first_uri["uri"])).contents[0].text)
        return f"{first_uri['uri']} resolves on the catalog: {book['title']}"

    search_http = search_mcp.removesuffix("/mcp")

    async def search_rest() -> str:
        docs = await http.get(f"{search_http}/api/docs")
        assert "swagger-ui" in docs.text, f"Swagger UI not served at /api/docs (HTTP {docs.status_code})"
        r = await http.get(f"{search_http}/api/search", params={"q": query, "k": 3})
        assert r.status_code == 200, f"GET /api/search: HTTP {r.status_code}: {r.text[:200]}"
        ids = [h["id"] for h in r.json()["results"]]
        assert "b3" in ids, f"Learning SPARQL not in top 3: {ids}"
        return f"GET /api/search → {ids}; Swagger UI served"

    await check(f"semantic_search('{query}') returns linked results", search_server)
    if first_uri:
        await check("the result's uri resolves on the catalog server (the link)", follow_link)
    await check("REST API (/api) and Swagger UI (/api/docs)", search_rest)

    print(f"\n3. REST facade over MCP + search page  ({rest})")

    async def rest_api() -> str:
        r = await http.get(f"{rest}/api/search", params={"q": query, "k": 2})
        assert r.status_code == 200, f"HTTP {r.status_code}: {r.text[:200]}"
        results_ = r.json()["results"]
        assert len(results_) == 2 and results_[0]["uri"].startswith("books://")
        bad = await http.get(f"{rest}/api/search", params={"q": ""})
        assert bad.status_code == 422, f"empty query gave HTTP {bad.status_code}"
        page = await http.get(f"{rest}/")
        assert "<form" in page.text, "search page not served"
        return f"top hit: {results_[0]['title']}; empty query → 422; page served"

    await check("GET /api/search → MCP → pgvector", rest_api)

    print(f"\n4. PostgreSQL + pgvector  ({db_url.split('@')[-1]})")

    async def database() -> str:
        import psycopg

        with psycopg.connect(db_url, connect_timeout=5) as conn:
            version = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
            assert version, "extension vector not enabled"
            ids = {r[0] for r in conn.execute("SELECT id FROM books")}
            embedders = {r[0] for r in conn.execute("SELECT DISTINCT embedder FROM books")}
            conn.execute("SET enable_seqscan = off")
            plan = "\n".join(r[0] for r in conn.execute(
                "EXPLAIN SELECT id FROM books ORDER BY embedding <=> (SELECT embedding FROM books LIMIT 1) LIMIT 5"))
        assert len(embedders) == 1, f"mixed embedders in the index: {embedders}"
        if catalog_ids:
            assert ids == catalog_ids, f"index out of sync: missing {sorted(catalog_ids - ids)}, " \
                                       f"extra {sorted(ids - catalog_ids)} (run reindex)"
        assert "books_embedding_hnsw" in plan, "HNSW index not usable"
        return f"pgvector {version[0]}; {len(ids)} books embedded with '{embedders.pop()}'; HNSW index usable"

    await check("index mirrors the catalog, one embedder, HNSW usable", database)

    if args.write:
        print("\n5. Linked write flow  (modifies the catalog!)")

        async def write_flow() -> str:
            title = f"Smoke Test Book {int(time.time())}"
            async with session(catalog_mcp, token) as c:
                added = structured(await c.call_tool("add_book", {
                    "title": title, "author": "Smoke Test", "year": 2026, "topics": ["testing"],
                    "description": "A temporary book about accessible web pages for screen-reader users."}))
            async with session(search_mcp) as s:
                report_ = structured(await s.call_tool("reindex", {}))
                hits = structured(await s.call_tool(
                    "semantic_search", {"query": "accessible web pages for screen-reader users", "k": 3}))
            assert added["id"] in [h["id"] for h in hits], f"new book not in top 3: {[h['title'] for h in hits]}"
            return (f"add_book → {added['id']}; reindex read {report_['indexed_books']} books from "
                    f"{report_['source'].split(' at ')[0]}; semantic_search finds it")

        await check("add_book → reindex → semantic_search", write_flow)

    await http.aclose()
    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke-test the running MCP + pgvector stack")
    parser.add_argument("--docker", action="store_true", help="use Docker service names (run via `compose run cli`)")
    parser.add_argument("--write", action="store_true", help="also add a test book and reindex (changes the catalog)")
    parser.add_argument("--catalog-url", help="Book Catalog base URL (default http://localhost:8000)")
    parser.add_argument("--search-url", help="book-search MCP endpoint (default http://localhost:8001/mcp)")
    parser.add_argument("--rest-url", help="REST API base URL (default http://localhost:8002)")
    parser.add_argument("--database-url", help="PostgreSQL URL (default postgresql://rag:rag@localhost:5432/rag)")
    sys.exit(anyio.run(main, parser.parse_args()))
