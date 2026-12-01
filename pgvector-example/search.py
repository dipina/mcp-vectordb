"""Semantic search over the book catalog: find books by *meaning*, not by words.

Usage::

    python search.py "how do I query a knowledge graph?"
    python search.py "an app that keeps working without internet" --k 3
    python search.py "storing data reliably" --topic databases
    python search.py "anything" --explain        # show the query plan

Compare with the keyword tool ``search_books`` of the Book Catalog MCP server,
which only counts the words you typed: here a paraphrase such as "an app that keeps
working without internet" can still reach *Progressive Web Apps*.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from typing import Any

from db import connect
from embeddings import get_embedder

# <=> is pgvector's cosine *distance* (0 = same direction, 2 = opposite).
# ORDER BY distance + LIMIT is the pattern the HNSW index can accelerate.
# topics @> ARRAY[...] ("contains") is the pattern the GIN index accelerates.
SEARCH_SQL = """
SELECT id, title, author, year, topics, description, embedding <=> %(q)s AS distance
FROM books
WHERE (%(topic)s::text IS NULL OR topics @> ARRAY[%(topic)s::text])
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


@dataclass
class Hit:
    """One search result: a catalog book plus its distance to the query."""

    id: str
    title: str
    author: str
    year: int | None
    topics: list[str] = field(default_factory=list)
    description: str = ""
    distance: float = 0.0

    @property
    def similarity(self) -> float:
        """Cosine similarity in [-1, 1] (1 - cosine distance)."""
        return 1.0 - self.distance

    @property
    def uri(self) -> str:
        """The same book as a resource of the Book Catalog MCP server."""
        return f"books://{self.id}"


class EmbedderMismatchError(RuntimeError):
    """The index was built with a different embedder than the one used to search."""


def check_embedder(cur: Any, embedder_name: str) -> None:
    """Refuse to compare vectors from different models (the results would be random).

    Args:
        cur: Open cursor.
        embedder_name: Name of the embedder used for the query vector.

    Raises:
        EmbedderMismatchError: If the stored vectors come from another embedder.
    """
    cur.execute("SELECT embedder FROM books WHERE embedder <> '' LIMIT 1")
    row = cur.fetchone()
    if row and row[0] != embedder_name:
        raise EmbedderMismatchError(
            f"The index was built with '{row[0]}' but this search uses '{embedder_name}'. "
            "Set EMBEDDER to match, or re-run ingest.py (or the reindex tool) with the new embedder.")


def search(query: str, k: int = 5, topic: str | None = None,
           embedder_name: str | None = None, database_url: str | None = None) -> list[Hit]:
    """Return the ``k`` books closest in meaning to ``query``.

    Args:
        query: Natural-language question.
        k: Number of results.
        topic: Optional filter: only books tagged with this topic (exact match).
        embedder_name: Must be the same embedder used at ingestion time.
        database_url: Optional connection URL.

    Returns:
        Hits ordered from most to least similar.

    Raises:
        EmbedderMismatchError: If the index was built with another embedder.
    """
    embedder = get_embedder(embedder_name)
    with connect(database_url) as conn, conn.cursor() as cur:
        check_embedder(cur, embedder.name)
        q_vec = embedder.embed([query])[0]
        cur.execute("SET hnsw.ef_search = 40")  # recall/speed knob for HNSW (default 40)
        cur.execute(SEARCH_SQL, {"q": q_vec, "k": k, "topic": topic.lower() if topic else None})
        return [Hit(*row) for row in cur.fetchall()]


def explain(query: str, embedder_name: str | None = None) -> str:
    """Show the execution plan of a nearest-neighbour query.

    With only a handful of rows Postgres prefers a sequential scan; forcing
    ``enable_seqscan = off`` reveals that the HNSW index *can* be used.

    Args:
        query: Natural-language question.
        embedder_name: Embedder used for the query vector.

    Returns:
        The textual EXPLAIN output.
    """
    q_vec = get_embedder(embedder_name).embed([query])[0]
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SET enable_seqscan = off")
        cur.execute("EXPLAIN SELECT id FROM books ORDER BY embedding <=> %s LIMIT 5", (q_vec,))
        # Shorten the 384-number vector literal so the plan stays readable.
        return "\n".join(re.sub(r"'\[[^\]]{60,}\]'", "'[…query vector…]'", row[0])
                         for row in cur.fetchall())


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Semantic book search with pgvector")
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--topic", default=None, help="only books with this topic, e.g. databases")
    parser.add_argument("--embedder", default=None, help="sentence-transformers | openai | hashing")
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()

    if args.explain:
        print(explain(args.query, args.embedder))
        return
    for rank, hit in enumerate(search(args.query, args.k, args.topic, args.embedder), 1):
        print(f"{rank}. [{hit.similarity:+.3f}] {hit.title} — {hit.author} ({hit.year})  {hit.uri}")
        print(f"   {hit.description[:110]}…")


if __name__ == "__main__":
    main()
