"""Book Catalog MCP server.

A deliberately small Model Context Protocol (MCP) server that shows the three
server primitives defined by the protocol:

* **Tools** - functions the model may call (``search_books``, ``add_book``,
  ``catalog_stats``).
* **Resources** - read-only data the host application can load into context
  (``catalog://books`` and the template ``books://{book_id}``).
* **Prompts** - reusable, parameterised prompt templates
  (``recommend_reading``).

Run it with either transport::

    python server.py                      # stdio (default, for desktop hosts)
    python server.py --transport http     # Streamable HTTP on :8000/mcp (see web.py:
                                          # CORS, allowed origins, API-key/OAuth auth,
                                          # browser client at http://localhost:8000/)

Built with the official MCP Python SDK v2 (``pip install "mcp>=2.3,<3"``).

``books.json`` is shared with ``../pgvector-example``: that folder embeds the same
books into PostgreSQL and serves *semantic* search through a second MCP server,
whose results link back here as ``books://{id}`` resources. ``search_books`` below
is the *keyword* counterpart: it only finds books that contain your words.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from mcp.server import MCPServer
from mcp.server.auth.provider import TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.types import ToolAnnotations

DATA_FILE: Path = Path(os.environ.get("BOOKS_FILE", Path(__file__).with_name("books.json")))


class Book(BaseModel):
    """A catalog entry. Pydantic models give tools typed, structured output."""

    id: str
    title: str
    author: str
    year: int = Field(ge=0, le=2100)
    topics: list[str] = Field(default_factory=list)
    description: str = ""


class CatalogStats(BaseModel):
    """Aggregate figures about the catalog."""

    total_books: int
    oldest_year: int | None
    newest_year: int | None
    top_topics: dict[str, int]


def load_books(path: Path | None = None) -> list[Book]:
    """Load the catalog from a JSON file.

    Args:
        path: Location of the JSON array of books (defaults to ``DATA_FILE``).

    Returns:
        The parsed list of books (empty if the file does not exist).
    """
    path = path or DATA_FILE
    if not path.exists():
        return []
    return [Book(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def save_books(books: list[Book], path: Path | None = None) -> None:
    """Persist the catalog back to disk.

    Args:
        books: The full catalog to write.
        path: Destination JSON file (defaults to ``DATA_FILE``).
    """
    (path or DATA_FILE).write_text(
        json.dumps([b.model_dump() for b in books], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# --------------------------------------------------------------------- tools
def search_books(query: str, max_results: int = 5) -> list[Book]:
    """Keyword search: books whose title, author, topics or description contain the words.

    For search by *meaning* (synonyms, paraphrases), use ``semantic_search`` on the
    pgvector MCP server, which indexes these same books.

    Args:
        query: Free-text query, e.g. "rdf" or "Kleppmann".
        max_results: Maximum number of books to return.

    Returns:
        Matching books, best matches first.
    """
    terms = [t for t in query.lower().split() if t]
    scored: list[tuple[int, Book]] = []
    for book in load_books():
        haystack = " ".join([book.title, book.author, *book.topics, book.description]).lower()
        score = sum(haystack.count(term) for term in terms)
        if score:
            scored.append((score, book))
    scored.sort(key=lambda pair: (-pair[0], pair[1].title))
    return [book for _, book in scored[:max_results]]


def add_book(title: str, author: str, year: int, topics: list[str] | None = None,
             description: str = "") -> Book:
    """Add a new book to the catalog.

    To make it findable by meaning too, call ``reindex`` on the pgvector MCP server.

    Args:
        title: Book title.
        author: Author name(s).
        year: Publication year.
        topics: Optional list of lowercase topic labels.
        description: One or two sentences about the book (used by semantic search).

    Returns:
        The stored book, including its generated id.

    Raises:
        ToolError: If a book with the same title already exists. ``ToolError`` (unlike
            other exceptions, which the SDK hides as crashes) shows its message to the model.
    """
    books = load_books()
    if any(b.title.lower() == title.lower() for b in books):
        raise ToolError(f"'{title}' is already in the catalog")
    book = Book(id=f"b{len(books) + 1}", title=title, author=author, year=year,
                topics=[t.lower() for t in (topics or [])], description=description)
    books.append(book)
    save_books(books)
    return book


def catalog_stats() -> CatalogStats:
    """Summarise the catalog: size, year range and most frequent topics.

    Returns:
        Aggregate statistics as structured output.
    """
    books = load_books()
    years = [b.year for b in books]
    topics = Counter(t for b in books for t in b.topics)
    return CatalogStats(
        total_books=len(books),
        oldest_year=min(years, default=None),
        newest_year=max(years, default=None),
        top_topics=dict(topics.most_common(5)),
    )


# ----------------------------------------------------------------- resources
def all_books() -> str:
    """The complete catalog as a JSON document."""
    return json.dumps([b.model_dump() for b in load_books()], indent=2, ensure_ascii=False)


def book_by_id(book_id: str) -> str:
    """A single book, addressed by its id (resource template).

    Args:
        book_id: Identifier such as ``b1``.

    Returns:
        The book serialised as JSON.

    Raises:
        ResourceNotFoundError: If no book has that id (the client sees this message).
    """
    for book in load_books():
        if book.id == book_id:
            return book.model_dump_json(indent=2)
    raise ResourceNotFoundError(f"No book with id '{book_id}'")


# ------------------------------------------------------------------- prompts
def recommend_reading(topic: str, level: Literal["beginner", "advanced"] = "beginner") -> str:
    """Prompt template asking the model to build a reading list.

    Args:
        topic: Subject the user wants to learn.
        level: Target reader level.

    Returns:
        The prompt text the host sends to the model.
    """
    return (
        f"Using the book-catalog tools, find books about '{topic}' and propose an "
        f"ordered reading list for a {level} reader. Explain in one sentence why "
        "each book is in that position."
    )


# ------------------------------------------------------------------- factory
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False,
                         idempotent_hint=False, open_world_hint=False)


def build_server(read_only: bool = False, token_verifier: TokenVerifier | None = None,
                 auth: AuthSettings | None = None) -> MCPServer:
    """Create the Book Catalog server and register its primitives.

    A factory (instead of decorators on a global object) lets the same tools be
    served with different security settings: plain stdio, HTTP with an API key,
    or HTTP protected by OAuth (see ``web.py``).

    Args:
        read_only: Omit ``add_book`` (recommended when exposing the server publicly).
        token_verifier: Validates OAuth bearer tokens (OAuth mode only).
        auth: OAuth resource-server settings (OAuth mode only).

    Returns:
        A configured ``MCPServer``.
    """
    server = MCPServer(
        name="book-catalog",
        title="Book Catalog",
        version="1.1.0",
        instructions=(
            "A small library catalog. Use search_books to find books containing given words, "
            "read books://{id} for details"
            + ("." if read_only else " and add_book to register new titles.")
        ),
        token_verifier=token_verifier,
        auth=auth,
    )
    # Annotations tell hosts (ChatGPT, Claude…) which tools are safe to run
    # without asking the user for confirmation.
    server.tool(title="Search books", annotations=READ_ONLY)(search_books)
    server.tool(title="Catalog statistics", annotations=READ_ONLY)(catalog_stats)
    if not read_only:
        server.tool(title="Add a book", annotations=WRITES)(add_book)
    server.resource("catalog://books", mime_type="application/json", title="Whole catalog")(all_books)
    server.resource("books://{book_id}", mime_type="application/json", title="Book by id")(book_by_id)
    server.prompt(title="Recommend reading")(recommend_reading)
    return server


# Default instance: used by stdio, by the in-memory tests and by `mcp dev`-style tools.
mcp = build_server(read_only=os.environ.get("MCP_READ_ONLY", "").lower() in {"1", "true", "yes"})


def main() -> None:
    """Parse CLI options and start the server on the chosen transport."""
    parser = argparse.ArgumentParser(description="Book Catalog MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default=None, help="HTTP bind address (default $MCP_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="HTTP port (default $MCP_PORT or 8000)")
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run()  # JSON-RPC over stdin/stdout: never print() to stdout here!
    else:
        import web  # HTTP needs CORS/auth/origin handling: see web.py

        web.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
