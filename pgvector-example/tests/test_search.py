"""Search over the indexed catalog (needs Postgres; uses the offline hashing embedder)."""

from __future__ import annotations

from catalog import read_books_file
from db import connect
from ingest import index_books
from search import search


def test_returns_k_ordered_hits_with_catalog_links() -> None:
    hits = search("SPARQL query language for RDF graphs", k=3)
    assert len(hits) == 3
    assert hits[0].id == "b3" and hits[0].uri == "books://b3"
    assert hits[0].distance <= hits[1].distance <= hits[2].distance


def test_topic_filter_uses_catalog_topics() -> None:
    hits = search("service worker offline cache", k=5, topic="web development")
    assert hits and all("web development" in h.topics for h in hits)
    assert hits[0].title == "Progressive Web Apps"


def test_index_mirrors_the_catalog() -> None:
    books = read_books_file()
    with connect() as conn:
        assert conn.execute("SELECT count(*) FROM books").fetchone()[0] == len(books)
    index_books(books[:-1])                      # a book removed from the catalog…
    with connect() as conn:                      # …disappears from the index
        ids = {row[0] for row in conn.execute("SELECT id FROM books")}
    assert books[-1]["id"] not in ids and len(ids) == len(books) - 1
