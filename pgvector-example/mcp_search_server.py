"""Semantic book search as an MCP server: the companion of the Book Catalog server.

Both servers work on the same books. The Book Catalog (``../mcp-example``) owns
them and offers *keyword* search; this server keeps a pgvector index of them and
offers search by *meaning*. Every result carries the catalog id and the resource
URI ``books://{id}``, which a host can read from the Book Catalog server.

Tools:

* ``semantic_search(query, k, topic)`` - nearest books in embedding space (read-only).
* ``reindex()`` - re-read the catalog (through MCP if ``CATALOG_MCP_URL`` is set,
  else from ``books.json``) and re-embed it, e.g. after ``add_book``.

Two transports, like the Book Catalog server::

    python mcp_search_server.py                     # stdio: a host launches it as a subprocess
    python mcp_search_server.py --transport http    # Streamable HTTP on http://localhost:8001/mcp
                                                    # + REST API, Swagger UI at /api/docs

Try it in the MCP Inspector::

    npx @modelcontextprotocol/inspector python mcp_search_server.py

Needs a populated database (run ``ingest.py`` first). It has no authentication,
so keep the HTTP port on localhost or a private Docker network.
"""

from __future__ import annotations

import argparse
import os

import anyio
from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.routing import Mount

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from catalog import load_books
from ingest import index_books
from search import EmbedderMismatchError, search

mcp = MCPServer(
    name="book-search", title="Semantic Book Search", version="2.0.0",
    instructions=("Finds catalog books by meaning (synonyms, paraphrases, descriptions of a need). "
                  "Results include `uri` (books://{id}), readable from the book-catalog server, "
                  "and `id`, the same id the book-catalog tools use. After add_book on the "
                  "book-catalog server, call reindex so the new book becomes searchable."))


class BookHit(BaseModel):
    """A catalog book ranked by semantic similarity to the query."""

    id: str
    uri: str
    title: str
    author: str
    year: int | None
    topics: list[str]
    description: str
    similarity: float


class ReindexReport(BaseModel):
    """Outcome of a re-index."""

    indexed_books: int
    source: str


@mcp.tool(title="Semantic book search", annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
def semantic_search(query: str, k: int = 3, topic: str | None = None) -> list[BookHit]:
    """Find the books whose meaning is closest to the query (pgvector, cosine distance).

    Unlike keyword search, this matches synonyms and paraphrases of what a book is about.

    Args:
        query: What the user is looking for, in natural language.
        k: How many books to return.
        topic: Optional filter: only books tagged with this topic, e.g. "databases".

    Returns:
        Books ordered by similarity, each with its catalog id and resource URI.

    Raises:
        ToolError: For configuration problems the host should see (embedder mismatch,
            missing OpenAI key). Other exceptions are hidden from the client by the SDK.
    """
    try:
        hits = search(query, k, topic)
    except (EmbedderMismatchError, RuntimeError) as exc:
        raise ToolError(str(exc)) from exc
    return [BookHit(id=h.id, uri=h.uri, title=h.title, author=h.author, year=h.year,
                    topics=h.topics, description=h.description, similarity=round(h.similarity, 4))
            for h in hits]


@mcp.tool(title="Re-index the catalog",
          annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                      idempotent_hint=True, open_world_hint=False))
async def reindex() -> ReindexReport:
    """Re-read the Book Catalog and rebuild the embeddings, so new books become searchable.

    Returns:
        How many books were indexed and where they were read from.

    Raises:
        ToolError: If the embedder can't be created (e.g. missing OpenAI key).
    """
    books, source = await load_books()
    try:
        count = await anyio.to_thread.run_sync(index_books, books)  # embedding + SQL are blocking
    except RuntimeError as exc:
        raise ToolError(str(exc)) from exc
    return ReindexReport(indexed_books=count, source=source)


def allowed_host_names() -> list[str]:
    """Host names this server answers to: localhost plus ``MCP_ALLOWED_HOSTS``.

    Inside Docker Compose, other containers (the Inspector, the REST API) reach this
    server as ``pgvector-search:8001``, a Host header that would be rejected by
    default. Extra names come from ``MCP_ALLOWED_HOSTS`` (comma-separated).

    Returns:
        Bare host names, without ports.
    """
    return ["localhost", "127.0.0.1"] + [
        h.strip() for h in os.environ.get("MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]


def transport_security() -> TransportSecuritySettings:
    """Anti DNS-rebinding check for ``/mcp`` that also accepts Docker service names.

    Returns:
        Settings for ``streamable_http_app``.
    """
    names = allowed_host_names()
    hosts = names + [f"{n}:*" for n in names]
    origins = [f"http://{n}:*" for n in names]
    return TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                     allowed_hosts=hosts, allowed_origins=origins)


def build_http_app(host: str = "127.0.0.1") -> Starlette:
    """The HTTP application: MCP at ``/mcp`` and REST at ``/api`` (Swagger UI at ``/api/docs``).

    Args:
        host: Bind address, passed to the SDK.

    Returns:
        A Starlette application ready for uvicorn.
    """
    from search_rest import build_rest_app  # imported here: search_rest imports this module

    app = mcp.streamable_http_app(streamable_http_path="/mcp", host=host,
                                  transport_security=transport_security())
    app.router.routes.append(Mount("/api", app=build_rest_app(allowed_host_names()), name="rest"))
    return app


def main() -> None:
    """Parse CLI options and start the server on the chosen transport."""
    parser = argparse.ArgumentParser(description="Semantic book search as an MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default=os.environ.get("MCP_HOST", "127.0.0.1"),
                        help="HTTP bind address (0.0.0.0 inside Docker)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("MCP_PORT", "8001")))
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run()  # JSON-RPC over stdin/stdout: never print() to stdout here!
        return

    import uvicorn  # installed with mcp

    print(f"MCP endpoint:           http://localhost:{args.port}/mcp")
    print(f"REST API + Swagger UI:  http://localhost:{args.port}/api/docs")
    uvicorn.run(build_http_app(args.host), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
