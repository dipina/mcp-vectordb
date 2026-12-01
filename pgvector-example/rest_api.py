"""The simplest RESTful API on top of an MCP server: a search box for the book catalog.

    Browser ──GET /api/search?q=…──► this FastAPI app ──MCP tools/call──► mcp_search_server.py ──SQL──► pgvector

The app has no database code and no embedding model: it is an MCP *client*. Each
request opens a session to the MCP server, calls its ``semantic_search`` tool and
returns the tool's structured result as JSON. No LLM is involved, so no API key is
needed: the REST endpoint itself decides which tool to call.

Run (with the MCP server already running on http://localhost:8001/mcp)::

    python mcp_search_server.py --transport http    # terminal 1
    python rest_api.py                              # terminal 2, then open http://localhost:8002/
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from mcp import Client

MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://localhost:8001/mcp")
INDEX_HTML = Path(__file__).with_name("web") / "index.html"

app = FastAPI(title="Semantic book search", version="2.0.0",
              description="REST facade over the pgvector book-search MCP server.")


async def call_semantic_search(query: str, k: int, topic: str | None,
                               server: Any = None) -> list[dict[str, Any]]:
    """Call the ``semantic_search`` MCP tool and return its books.

    This is the whole MCP conversation: ``initialize`` (when the ``Client`` context
    opens), then ``tools/call``, then the session closes.

    Args:
        query: Natural-language question.
        k: Number of books to return.
        topic: Optional topic filter.
        server: What to connect to. Defaults to the Streamable HTTP URL in
            ``MCP_SERVER_URL``; tests pass the server object for an in-memory session.

    Returns:
        Books as dictionaries (id, uri, title, author, year, topics, description, similarity).

    Raises:
        RuntimeError: If the tool reports an error.
    """
    arguments: dict[str, Any] = {"query": query, "k": k}
    if topic:
        arguments["topic"] = topic
    async with Client(server or MCP_SERVER_URL) as client:
        result = await client.call_tool("semantic_search", arguments)
    if result.is_error:
        raise RuntimeError(result.content[0].text if result.content else "tool error")
    # A tool returning a list is wrapped by MCP as {"result": [...]} in structuredContent.
    return (result.structured_content or {}).get("result", [])


def root_cause(exc: BaseException) -> BaseException:
    """Unwrap the ExceptionGroups that anyio (used by the MCP SDK) wraps errors in.

    Args:
        exc: The caught exception.

    Returns:
        The first innermost exception, e.g. ``ConnectError``.
    """
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


@app.get("/api/search")
async def search(q: str = Query(min_length=1, description="Question in plain language"),
                 k: int = Query(3, ge=1, le=10),
                 topic: str | None = None) -> dict[str, Any]:
    """Semantic search over the book catalog, delegated to the MCP server.

    Args:
        q: Natural-language question.
        k: Number of books to return (1-10).
        topic: Optional filter, e.g. "semantic web" or "databases".

    Returns:
        The query and the books, most similar first.

    Raises:
        HTTPException: 502 if the MCP server is unreachable or the tool fails.
    """
    try:
        hits = await call_semantic_search(q, k, topic)
    except Exception as exc:  # noqa: BLE001 - any MCP failure is a bad gateway for the browser
        cause = root_cause(exc)
        raise HTTPException(status_code=502, detail=(
            f"MCP server at {MCP_SERVER_URL} failed ({type(cause).__name__}: {cause}). "
            "Is `python mcp_search_server.py --transport http` running?")) from exc
    return {"query": q, "k": k, "topic": topic, "results": hits}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the one-page HTML client.

    Returns:
        ``web/index.html``.
    """
    return FileResponse(INDEX_HTML)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("API_HOST", "127.0.0.1"),
                port=int(os.environ.get("API_PORT", "8002")))
