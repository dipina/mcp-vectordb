"""Database helpers: connection with pgvector type registration."""

from __future__ import annotations

import os

import psycopg
from pgvector.psycopg import register_vector

import settings  # noqa: F401 - loads .env (e.g. DATABASE_URL)

DEFAULT_URL: str = "postgresql://rag:rag@localhost:5432/rag"


def connect(url: str | None = None) -> psycopg.Connection:
    """Open a connection that understands the ``vector`` type.

    ``register_vector`` lets psycopg send NumPy arrays as ``vector`` values and
    read ``vector`` columns back as NumPy arrays.

    Args:
        url: libpq connection URL; defaults to ``$DATABASE_URL`` or the Compose default.

    Returns:
        An open psycopg connection (use it as a context manager).
    """
    conn = psycopg.connect(url or os.environ.get("DATABASE_URL", DEFAULT_URL), autocommit=True)
    register_vector(conn)
    return conn
