"""RESTful interface of the Book Search microservice, with Swagger UI.

Like the Book Catalog, this service now has two front doors on one port (8001):

* ``/mcp``  - MCP (JSON-RPC 2.0) for AI hosts and agents.
* ``/api``  - REST + JSON described by OpenAPI.
  Swagger UI: http://localhost:8001/api/docs  (spec: ``/api/openapi.json``).

Both call the same functions as the MCP tools (no MCP round trip):

=====================  =========================
REST                   MCP equivalent
=====================  =========================
GET  /api/search       tool ``semantic_search``
POST /api/reindex      tool ``reindex``
=====================  =========================

Compare with ``rest_api.py`` (port 8002), which offers the same search over REST
but is a separate program that reaches this service *through MCP*, as a client.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from mcp.server.mcpserver.exceptions import ToolError
from mcp_search_server import BookHit, ReindexReport, reindex, semantic_search


class SearchResponse(BaseModel):
    """The query that was run and the books found, most similar first."""

    query: str
    k: int
    topic: str | None
    results: list[BookHit]


def build_rest_app(allowed_hosts: list[str] | None = None) -> FastAPI:
    """Create the REST app that ``mcp_search_server.py`` mounts at ``/api``.

    Args:
        allowed_hosts: ``Host`` headers to accept (anti DNS-rebinding, same list
            as ``/mcp``); ``None`` or ``["*"]`` accepts any host.

    Returns:
        A FastAPI application whose Swagger UI is at ``/docs`` (``/api/docs`` once mounted).
    """
    app = FastAPI(
        title="Book Search REST API",
        version="2.0.0",
        description=("REST view of the **book-search** microservice: semantic search over the "
                     "catalog with PostgreSQL + pgvector. AI hosts use the same operations through "
                     "MCP at `/mcp` (tools `semantic_search`, `reindex`).\n\n"
                     "Every result has `id` and `uri` (`books://{id}`): the book's id in the "
                     "**book-catalog** microservice, e.g. `GET http://localhost:8000/api/books/{id}` "
                     "(Swagger UI: http://localhost:8000/api/docs)."),
        openapi_tags=[{"name": "search", "description": "Find books by meaning"},
                      {"name": "index", "description": "Keep the vector index in sync with the catalog"}],
    )
    if allowed_hosts and "*" not in allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    @app.get("/search", tags=["search"], summary="Semantic search",
             responses={503: {"description": "Index or embedder not usable (e.g. embedder mismatch, missing key)"}})
    def search(q: Annotated[str, Query(min_length=1, description="What you are looking for, in plain language",
                                       examples=["an app that keeps working without internet"])],
               k: Annotated[int, Query(ge=1, le=20, description="How many books")] = 3,
               topic: Annotated[str | None, Query(description="Only books with this topic",
                                                  examples=["databases"])] = None) -> SearchResponse:
        """Books whose meaning is closest to the query (MCP: tool ``semantic_search``)."""
        try:
            hits = semantic_search(q, k, topic)
        except ToolError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        return SearchResponse(query=q, k=k, topic=topic, results=hits)

    @app.post("/reindex", tags=["index"], summary="Re-index the catalog",
              responses={503: {"description": "Embedder not usable (e.g. missing OpenAI key)"}})
    async def reindex_catalog() -> ReindexReport:
        """Re-read the catalog and rebuild the embeddings (MCP: tool ``reindex``).

        Call it after ``POST http://localhost:8000/api/books`` so the new book becomes
        searchable. The catalog is read through MCP when ``CATALOG_MCP_URL`` is set,
        otherwise from ``books.json``.
        """
        try:
            return await reindex()
        except ToolError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return app
