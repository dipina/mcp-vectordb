"""RESTful interface of the Book Catalog microservice, with Swagger UI.

The same service now has two front doors on the same port (8000):

* ``/mcp``  - MCP (JSON-RPC 2.0), for AI hosts and agents. No OpenAPI: MCP describes
  itself with ``tools/list`` and ``resources/list`` instead.
* ``/api``  - plain REST + JSON, described by OpenAPI, for ordinary programs.
  Swagger UI: http://localhost:8000/api/docs  (spec: ``/api/openapi.json``).

Both doors call the *same* Python functions of ``server.py``; REST does not go
through MCP. So the two interfaces always agree:

=======================  ==========================================
REST                     MCP equivalent
=======================  ==========================================
GET  /api/books          resource ``catalog://books``
GET  /api/books/{id}     resource ``books://{id}``
GET  /api/books/search   tool ``search_books``
GET  /api/stats          tool ``catalog_stats``
POST /api/books          tool ``add_book`` (absent when read-only)
=======================  ==========================================

Security follows the MCP endpoint's settings (see ``web.py``): the same API keys
or OAuth tokens are required, and the same host names are accepted.
"""

from __future__ import annotations

import hmac
from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import server
from mcp.server.auth.provider import TokenVerifier
from mcp.server.mcpserver.exceptions import ToolError
from server import Book, CatalogStats

bearer_scheme = HTTPBearer(auto_error=False, description="API key (MCP_AUTH=apikey) or OAuth access token")
api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False, description="API key (MCP_AUTH=apikey)")


class NewBook(BaseModel):
    """Body of ``POST /api/books``: a book without its id (the catalog assigns it)."""

    title: str = Field(min_length=1, examples=["Linked Data"])
    author: str = Field(min_length=1, examples=["David Wood; Marsha Zaidman; Luke Ruth; Michael Hausenblas"])
    year: int = Field(ge=0, le=2100, examples=[2014])
    topics: list[str] = Field(default_factory=list, examples=[["linked data", "rdf", "semantic web"]])
    description: str = Field("", examples=["Publishing and consuming structured data on the Web with RDF and HTTP URIs."])


def make_auth_dependency(api_keys: list[str], token_verifier: TokenVerifier | None,
                         required_scopes: list[str]) -> Callable[..., Awaitable[None]]:
    """Build the dependency that protects every ``/api`` operation.

    Declaring ``bearer_scheme`` and ``api_key_scheme`` as parameters is what makes
    Swagger UI show the **Authorize** button for them.

    Args:
        api_keys: Accepted static keys (``MCP_AUTH=apikey``); empty to disable.
        token_verifier: OAuth token verifier (``MCP_AUTH=oauth``), or ``None``.
        required_scopes: Scopes an OAuth token must carry.

    Returns:
        An async FastAPI dependency that raises 401/403 when access is denied.
    """
    keys = [k.encode() for k in api_keys]

    def unauthorized(message: str) -> HTTPException:
        return HTTPException(status.HTTP_401_UNAUTHORIZED, message,
                             headers={"WWW-Authenticate": 'Bearer realm="book-catalog"'})

    async def require_auth(
        bearer: Annotated[HTTPAuthorizationCredentials | None, Security(bearer_scheme)],
        api_key: Annotated[str | None, Security(api_key_scheme)],
    ) -> None:
        """Accept a valid API key or OAuth token (or anything, when auth is off)."""
        if token_verifier is not None:
            token = await token_verifier.verify_token(bearer.credentials) if bearer else None
            if token is None:
                raise unauthorized("Send 'Authorization: Bearer <OAuth access token>'.")
            if not set(required_scopes) <= set(token.scopes):
                raise HTTPException(status.HTTP_403_FORBIDDEN, f"Token lacks scopes {required_scopes}")
        elif keys:
            presented = (bearer.credentials if bearer else api_key or "").encode()
            if not (presented and any(hmac.compare_digest(presented, k) for k in keys)):
                raise unauthorized("Send 'Authorization: Bearer <API key>' or 'X-API-Key: <API key>' "
                                   "(the server's MCP_API_KEYS).")

    return require_auth


def trusted_hosts(allowed_hosts: list[str]) -> list[str]:
    """Turn ``host[:port]`` entries into the names ``TrustedHostMiddleware`` expects.

    Args:
        allowed_hosts: Host names, optionally with a port or ``:*``.

    Returns:
        Bare host names (``"*"`` means any host).
    """
    names: list[str] = []
    for host in allowed_hosts:
        name = host[: host.index("]") + 1] if host.startswith("[") else host.split(":")[0]
        if name and name not in names:
            names.append(name)
    return names


def build_rest_app(read_only: bool = False, api_keys: list[str] | None = None,
                   token_verifier: TokenVerifier | None = None, required_scopes: list[str] | None = None,
                   allowed_hosts: list[str] | None = None) -> FastAPI:
    """Create the REST app that ``web.py`` mounts at ``/api``.

    Args:
        read_only: Leave out ``POST /api/books`` (like the MCP tool ``add_book``).
        api_keys: Keys required in API-key mode.
        token_verifier: Verifier required in OAuth mode.
        required_scopes: Scopes required in OAuth mode.
        allowed_hosts: ``Host`` headers to accept (anti DNS-rebinding, as on ``/mcp``);
            ``None`` or ``["*"]`` accepts any host.

    Returns:
        A FastAPI application whose Swagger UI is at ``/docs`` (``/api/docs`` once mounted).
    """
    app = FastAPI(
        title="Book Catalog REST API",
        version="1.1.0",
        description=("REST view of the **book-catalog** microservice. The same operations are "
                     "offered to AI hosts through MCP at `/mcp` (tools `search_books`, "
                     "`catalog_stats`, `add_book`; resources `catalog://books`, `books://{id}`).\n\n"
                     "To find books **by meaning**, use the book-search microservice: "
                     "http://localhost:8001/api/docs"),
        openapi_tags=[{"name": "books", "description": "Catalog entries (the source of truth)"},
                      {"name": "stats", "description": "Aggregate figures"}],
        dependencies=[Depends(make_auth_dependency(api_keys or [], token_verifier, required_scopes or []))],
    )
    if allowed_hosts and "*" not in allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=trusted_hosts(allowed_hosts))

    @app.get("/books", tags=["books"], summary="List all books")
    def list_books() -> list[Book]:
        """Every book in the catalog (MCP: resource ``catalog://books``)."""
        return server.load_books()

    # Declared before /books/{book_id}, otherwise "search" would be taken as an id.
    @app.get("/books/search", tags=["books"], summary="Keyword search")
    def search_books(q: Annotated[str, Query(min_length=1, description="Words to look for", examples=["rdf"])],
                     max_results: Annotated[int, Query(ge=1, le=50)] = 5) -> list[Book]:
        """Books whose title, author, topics or description contain the words (MCP: tool ``search_books``).

        For search by meaning, use ``GET /api/search`` on the book-search service (port 8001).
        """
        return server.search_books(q, max_results)

    @app.get("/books/{book_id}", tags=["books"], summary="Get one book",
             responses={404: {"description": "No book with that id"}})
    def get_book(book_id: Annotated[str, Path(description="Catalog id", examples=["b3"])]) -> Book:
        """One book by id (MCP: resource template ``books://{book_id}``)."""
        for book in server.load_books():
            if book.id == book_id:
                return book
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No book with id '{book_id}'")

    @app.get("/stats", tags=["stats"], summary="Catalog statistics")
    def stats() -> CatalogStats:
        """Size, year range and most frequent topics (MCP: tool ``catalog_stats``)."""
        return server.catalog_stats()

    if not read_only:
        @app.post("/books", tags=["books"], summary="Add a book", status_code=status.HTTP_201_CREATED,
                  responses={409: {"description": "A book with that title already exists"}})
        def add_book(book: NewBook) -> Book:
            """Add a book; the catalog assigns its id (MCP: tool ``add_book``).

            The new book is not searchable by meaning until the book-search service
            re-indexes: ``POST http://localhost:8001/api/reindex``.
            """
            try:
                return server.add_book(book.title, book.author, book.year, book.topics, book.description)
            except ToolError as exc:
                raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    return app
