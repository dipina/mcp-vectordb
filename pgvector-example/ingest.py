"""Embed every book of the catalog and sync the ``books`` table with it.

Usage::

    python ingest.py                                     # books from ../mcp-example/books.json
    CATALOG_MCP_URL=http://localhost:8000/mcp python ingest.py   # books read through MCP
    EMBEDDER=openai python ingest.py                     # embeddings from the OpenAI API (needs OPENAI_API_KEY)
    EMBEDDER=hashing python ingest.py                    # offline embedder (no model download)

Each book becomes one vector computed from ``title + description + topics``.
Re-running is safe: rows are upserted by catalog id, and books no longer in the
catalog are deleted, so the index always mirrors the catalog.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import anyio

from catalog import load_books
from db import connect
from embeddings import get_embedder

UPSERT_SQL = """
INSERT INTO books (id, title, author, year, topics, description, embedding, embedder, indexed_at)
VALUES (%(id)s, %(title)s, %(author)s, %(year)s, %(topics)s, %(description)s, %(embedding)s,
        %(embedder)s, now())
ON CONFLICT (id) DO UPDATE
   SET title = EXCLUDED.title, author = EXCLUDED.author, year = EXCLUDED.year,
       topics = EXCLUDED.topics, description = EXCLUDED.description,
       embedding = EXCLUDED.embedding, embedder = EXCLUDED.embedder, indexed_at = now()
"""

# Databases created before the "embedder" column existed get it on the next ingest.
MIGRATE_SQL = "ALTER TABLE books ADD COLUMN IF NOT EXISTS embedder text NOT NULL DEFAULT ''"


def book_text(book: dict[str, Any]) -> str:
    """The text whose meaning represents a book in vector space.

    Args:
        book: A catalog entry.

    Returns:
        Title, description and topics in one string.
    """
    topics = ", ".join(book.get("topics", []))
    return f"{book['title']}. {book.get('description', '')} Topics: {topics}."


def index_books(books: list[dict[str, Any]], embedder_name: str | None = None,
                database_url: str | None = None) -> int:
    """Embed the books and make the ``books`` table match them exactly.

    Args:
        books: Catalog entries (id, title, author, year, topics, description).
        embedder_name: Embedder to use (see ``embeddings.get_embedder``).
        database_url: Optional connection URL.

    Returns:
        Number of books indexed.
    """
    embedder = get_embedder(embedder_name)
    vectors = embedder.embed([book_text(b) for b in books])
    rows = [{"description": "", "topics": [], **b, "embedding": v, "embedder": embedder.name}
            for b, v in zip(books, vectors)]
    with connect(database_url) as conn, conn.transaction(), conn.cursor() as cur:  # all or nothing
        cur.execute(MIGRATE_SQL)
        cur.executemany(UPSERT_SQL, rows)
        cur.execute("DELETE FROM books WHERE NOT (id = ANY(%s))", ([b["id"] for b in books],))
    return len(books)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Embed the book catalog into pgvector")
    parser.add_argument("--catalog-url", default=None,
                        help="Book Catalog MCP endpoint (default: $CATALOG_MCP_URL; unset = read the file)")
    parser.add_argument("--embedder", default=None, help="sentence-transformers | openai | hashing")
    args = parser.parse_args()

    books, source = anyio.run(load_books, args.catalog_url)
    start = time.perf_counter()
    count = index_books(books, args.embedder)
    print(f"Indexed {count} books from {source} with '{get_embedder(args.embedder).name}' "
          f"in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
