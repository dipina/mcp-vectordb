-- Runs once, when the Postgres container initialises an empty data directory.
-- (Re-run manually with: docker compose exec -T db psql -U rag -d rag < db/init.sql)

CREATE EXTENSION IF NOT EXISTS vector;          -- pgvector

-- The SAME books as the Book Catalog MCP server (../mcp-example/books.json),
-- plus one embedding per book. The catalog stays the source of truth; this table
-- is a search index that ingest.py (or the MCP tool `reindex`) keeps in sync.
CREATE TABLE IF NOT EXISTS books (
    id          text PRIMARY KEY,               -- catalog id (b1, b2…) = resource books://{id}
    title       text NOT NULL,
    author      text NOT NULL,
    year        integer,
    topics      text[] NOT NULL DEFAULT '{}',
    description text NOT NULL DEFAULT '',
    embedding   vector(384) NOT NULL,           -- 384 = all-MiniLM-L6-v2 (and OpenAI, shortened)
    embedder    text NOT NULL DEFAULT '',       -- which model made the vector (search checks it)
    indexed_at  timestamptz NOT NULL DEFAULT now()
);

-- Approximate nearest-neighbour index for cosine distance (operator <=>).
-- HNSW: good recall/speed, no training step, can be built on an empty table.
CREATE INDEX IF NOT EXISTS books_embedding_hnsw
    ON books USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index so "books with topic X" filters (topics @> ARRAY['x']) stay cheap.
CREATE INDEX IF NOT EXISTS books_topics_gin ON books USING gin (topics);
