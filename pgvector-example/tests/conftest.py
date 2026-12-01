"""Shared fixtures: offline embedder, a reachable database, and a freshly indexed catalog."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["EMBEDDER"] = "hashing"          # no model download in tests
os.environ.pop("CATALOG_MCP_URL", None)     # read the catalog from books.json

from catalog import read_books_file  # noqa: E402
from db import connect  # noqa: E402
from ingest import index_books  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "no_db: unit test that needs no database")


@pytest.fixture(autouse=True)
def indexed_catalog(request: pytest.FixtureRequest) -> None:
    """Index ../mcp-example/books.json before every test, or skip without Postgres."""
    if request.node.get_closest_marker("no_db"):
        return
    try:
        with connect() as conn:
            conn.execute("SELECT 1 FROM books LIMIT 1")
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"database not available (did you apply db/init.sql?): {exc}")
    index_books(read_books_file())


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"
