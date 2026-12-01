# pgvector example: semantic search over the book catalog

This example uses **PostgreSQL as a vector database** through the **pgvector** extension. It indexes **the same 17 books** that the Book Catalog MCP server in `../mcp-example` serves. Each book gets an *embedding*: 384 numbers that capture what its description is about. You can then ask in plain language ("an app that keeps working without internet") and get back the books closest **in meaning**, even when they don't contain your words.

The search is then offered three ways:

- `search.py`, a command-line tool;
- `mcp_search_server.py`, a second **MCP server** (`book-search`) whose results link back to the catalog server;
- `rest_api.py`, a **REST API** with a search page, which itself is an MCP client of that server.

```
 ../mcp-example/books.json ◄── owns ── book-catalog MCP server (:8000)
          │                               │  resource catalog://books, books://{id}
          │ (file, or read through MCP) ◄─┘
          ▼
      ingest.py ──► embedding model ──► PostgreSQL + pgvector: table "books" (id = catalog id, HNSW index)
                   (text → 384 numbers)                         ▲
                                                               │ ORDER BY embedding <=> query LIMIT k
 "an app that works offline" ──► search.py / mcp_search_server.py (book-search, :8001)
                                          ▲ MCP                      results: id + uri books://{id}
 browser search box ──REST──► rest_api.py ┘ (:8002)
```

Stack: PostgreSQL 18 + pgvector 0.8 (Docker image), or any Postgres 13+ with pgvector installed by hand. On the Python side: Python 3.10+, psycopg 3, MCP Python SDK 2.3 and FastAPI. Embeddings come from one of three sources, chosen with `EMBEDDER` ([section 8](#8-the-three-embedders)):

- the **OpenAI API** (`text-embedding-3-small`), the default. It uses the project's single `OPENAI_API_KEY`, which lives in the repository root `.env` and is shared with the agent's LLM;
- the open-weight model `all-MiniLM-L6-v2`, running locally with PyTorch (optional; no key);
- an offline hashing fallback, for tests.

The code was also tested on PostgreSQL 16 + pgvector 0.6 installed from Ubuntu packages.

**Contents**
1. [Choose how to run it](#1-choose-how-to-run-it)
2. [Running it](#2-running-it) (Docker, hybrid, or manual install)
3. [Concepts in five minutes](#3-concepts-in-five-minutes)
4. [How this example is linked to the Book Catalog](#4-how-this-example-is-linked-to-the-book-catalog)
5. [Files and data model](#5-files-and-data-model)
6. [The SQL behind the search](#6-the-sql-behind-the-search)
7. [Browsing the database](#7-browsing-the-database)
8. [The three embedders: local model, OpenAI, hashing](#8-the-three-embedders)
9. [The search as an MCP server](#9-the-search-as-an-mcp-server)
10. [A search page and REST API on top of MCP](#10-a-search-page-and-rest-api-on-top-of-mcp)
11. [Tests](#11-tests) · [Scaling notes](#12-scaling-and-production-notes) · [Troubleshooting](#13-troubleshooting)

---

## 1. Choose how to run it

There are always two parts: the **database** (PostgreSQL with pgvector) and the **Python code** that embeds and searches. Each can run in Docker or on your machine:

| Setup | Database | Python code | You need | Best for |
|---|---|---|---|---|
| **A. All in Docker** | container | containers | Docker only | the quickest start, no local installs |
| **B. Hybrid** | container | your machine | Docker + Python 3.10+ | editing and debugging the code (recommended for the course) |
| **C. No Docker** | installed by hand | your machine | Python 3.10+, admin rights | lab machines without Docker, learning what the container does |

All three use the same connection settings: user `rag`, password `rag`, database `rag` on `localhost:5432`.

---

## 2. Running it

### 2.1 All in Docker

To get the full linked setup, start everything from the **repository root**: `cp .env.example .env`, set `OPENAI_API_KEY`, then `docker compose up -d --build`. To start only this example, still with the root `.env`:

```bash
cd pgvector-example
docker compose --env-file ../.env up -d --build   # the key comes from the root .env
docker compose ps                 # db "healthy", ingest "exited (0)", pgvector-search and rest-api "running"
docker compose logs ingest        # Indexed 17 books from … in …s
```

| Service | What it does | Where |
|---|---|---|
| `db` | PostgreSQL 18 + pgvector; `db/init.sql` creates the `books` table on first start | `localhost:5432` |
| `adminer` | Browser UI for the database | <http://localhost:8080> |
| `ingest` | One-off job: reads the catalog, embeds the books, then exits | — |
| `pgvector-search` | The `book-search` MCP server over HTTP | <http://localhost:8001/mcp> |
| `rest-api` | Search page + REST endpoint that calls the MCP server ([section 10](#10-a-search-page-and-rest-api-on-top-of-mcp)) | <http://localhost:8002/> |

`ingest` first tries to read the books through the Book Catalog MCP server (`http://book-catalog:8000/mcp`). When you start this folder on its own, that server doesn't exist, so it falls back to `../mcp-example/books.json`, which is mounted read-only. Its log says which source it used.

Search with the `cli` service, which runs any script in the same image:

```bash
docker compose run --rm cli search.py "how do I query a knowledge graph?"
docker compose run --rm cli search.py "storing data reliably" --topic databases
docker compose run --rm cli search.py "anything" --explain
```

**Other embedders** ([section 8](#8-the-three-embedders)):

- `EMBEDDER=sentence-transformers docker compose up -d --build` uses the local model: no key, but a ~1 GB image because of PyTorch.
- `EMBEDDER=hashing docker compose up -d --build` is fully offline and lexical.

Use the same `EMBEDDER` prefix for `docker compose run`.

To stop: `docker compose down`. Add `-v` to also delete the database volume. You need `-v` once if you used an earlier version of this example, which created a `documents` table.

### 2.2 Hybrid: database in Docker, Python on your machine

Start only the database and Adminer:

```bash
cd pgvector-example
cp .env.example .env              # optional: local overrides (credentials, host port)
docker compose up -d db adminer
docker compose ps                 # wait until db is "healthy"
```

Python: the repository uses **one virtualenv** for everything, created at its root (see the [top-level README](../README.md#3-option-b-hybrid-database-in-docker-python-on-your-machine)):

```bash
python -m venv .venv                                           # at the repository root
source .venv/bin/activate                                      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                           # set OPENAI_API_KEY (repository root)
cd pgvector-example
```

The scripts read the root `.env`, plus `pgvector-example/.env` for local overrides. A variable exported in your shell wins over both.

- **No OpenAI key?** Use the local model: `pip install -r pgvector-example/requirements-local-model.txt` (install the CPU-only PyTorch first, as that file explains), then set `EMBEDDER=sentence-transformers`. Its first run downloads `all-MiniLM-L6-v2` (~90 MB) from Hugging Face.
- **Offline?** Set `EMBEDDER=hashing` (Windows PowerShell: `$env:EMBEDDER="hashing"`).

Then index and search, as in [2.4](#24-index-and-search).

### 2.3 No Docker: install PostgreSQL and pgvector by hand

Follow **[INSTALL-POSTGRES.md](INSTALL-POSTGRES.md)**. It covers Ubuntu/Debian, Fedora/RHEL, macOS (Postgres.app, Homebrew), Windows (EDB installer + `nmake`, or WSL2) and building from source. In short:

```bash
# 1. install PostgreSQL and the pgvector package for the SAME major version (e.g. postgresql-18-pgvector)
# 2. as a superuser: create the user/database and enable the extension
sudo -u postgres psql -c "CREATE ROLE rag WITH LOGIN PASSWORD 'rag';" -c "CREATE DATABASE rag OWNER rag;"
sudo -u postgres psql -d rag -c "CREATE EXTENSION vector;"
# 3. as rag: create the table and indexes
psql "postgresql://rag:rag@localhost:5432/rag" -f db/init.sql
```

Then set up Python exactly as in 2.2 (skip the `docker compose` part) and continue with 2.4.

### 2.4 Index and search

From `pgvector-example/`, with the virtualenv active:

```bash
python ingest.py
# Indexed 17 books from file …/mcp-example/books.json in …s

python search.py "how do I query a knowledge graph?"
python search.py "an app that keeps working without internet" --k 3
python search.py "storing data reliably" --topic databases
python search.py "anything" --explain        # shows: Index Scan using books_embedding_hnsw
```

Each line shows the similarity, the book, and its link into the catalog server:

```
1. [+0.xxx] Progressive Web Apps — Jason Grigsby (2018)  books://b9
   Turning a website into an app that installs on a phone and keeps working without a connection…
```

Things to look for:

1. **Meaning beats words.** Compare with the catalog's keyword tool. For "semantic web", `search_books` in `../mcp-example` puts *Progressive Web Apps* second, only because its text contains "web". `semantic_search` ranks by what the books are about.
2. **The distractors.** The cookbook (b16) and the cycling novel (b17) should sink to the bottom for every technical question. Ask for "something to read on a summer holiday" and see what comes first.
3. **Compare embedders.** Re-index with `python ingest.py --embedder hashing` (or `--embedder openai`) and search with the same `--embedder`. With hashing, paraphrases that work with the semantic models fail, because it only sees shared words. Searching with an embedder different from the one used to index is refused with a clear error.

> The example rankings in this README are what the semantic model is expected to produce. The scores depend on the model version, so read them as relative, not absolute.

### 2.5 Index the catalog *through MCP*

With the Book Catalog server running over HTTP (`cd ../mcp-example && python server.py --transport http`), let the indexer read the books from it:

```bash
CATALOG_MCP_URL=http://localhost:8000/mcp python ingest.py
# Indexed 17 books from MCP resource catalog://books at http://localhost:8000/mcp in …s
```

Section 4 explains why that matters.

---

## 3. Concepts in five minutes

**Embeddings.** An embedding model maps a text to a vector, here of 384 numbers. Texts with similar meaning land close together, even when they share no words. "An installable app that works offline" lands near the *Progressive Web Apps* description.

**What gets embedded.** One vector per book, computed from `title + description + topics` (see `book_text()` in `ingest.py`). The `description` field was added to `books.json` for this purpose: a title alone carries too little meaning.

**Vector search** means "give me the k stored vectors closest to the query vector". Closeness is a distance function:

| pgvector operator | Distance | Use when | Index opclass |
|---|---|---|---|
| `<=>` | cosine distance = 1 − cos θ (0 … 2) | text embeddings (the usual choice) | `vector_cosine_ops` |
| `<->` | Euclidean (L2) | images, or when magnitude matters | `vector_l2_ops` |
| `<#>` | negative inner product | normalised vectors, max speed | `vector_ip_ops` |
| `<+>` | L1 (taxicab) | rarely needed | `vector_l1_ops` |

Because our vectors are L2-normalised, cosine distance, L2 distance and inner product all give the **same ranking**. The scores shown are *similarities* (1 − distance), so higher is better.

**Exact vs approximate.** Without an index, Postgres compares the query with every row: exact, but O(n). Approximate nearest-neighbour (ANN) indexes trade a little recall for a lot of speed:

| Index | How it works | Pros | Cons |
|---|---|---|---|
| **HNSW** (used here) | multi-layer proximity graph | best speed/recall; can be built on an empty table | slower build, more memory |
| **IVFFlat** | k-means clusters, then scan the nearest `probes` lists | fast build, small | build *after* loading data; recall depends on `lists` and `probes` |

Tuning knobs: `m` and `ef_construction` are set at build time. `SET hnsw.ef_search = 40` is set per query; 40 is the default, and higher means better recall but slower queries. pgvector 0.8 also adds **iterative index scans** (`SET hnsw.iterative_scan = relaxed_order`). With them, a `WHERE` filter combined with the ANN index still returns `k` rows.

**Keyword vs semantic search, side by side:**

| | `search_books` (book-catalog) | `semantic_search` (book-search) |
|---|---|---|
| Matches | the words you typed, counted in title/author/topics/description | the *meaning* of your question vs each book's meaning |
| "semantic web" | also *Progressive Web Apps* (it contains "web") | books about RDF, ontologies, Linked Data |
| "an app that keeps working without internet" | whichever books contain "app", "that", "working"… | *Progressive Web Apps* |
| Exact author or title ("Kleppmann") | ✔ reliable | ✘ names carry little meaning |
| Needs | nothing | an embedding model + a vector index |

Each has its strengths. Real systems often combine both as *hybrid search* ([section 12](#12-scaling-and-production-notes)).

**Why Postgres rather than a dedicated vector DB?** It gives you one system, with transactions, joins, backups, permissions and SQL filters (`WHERE 'databases' = ANY(topics)`) right next to the vectors. That's ideal up to several million vectors. Dedicated engines (Qdrant, Milvus, Weaviate…) pay off at very large scale or with specialised features.

---

## 4. How this example is linked to the Book Catalog

The two examples are two **MCP servers over the same domain**, with a clear split of responsibilities:

| | book-catalog (`../mcp-example/server.py`) | book-search (`mcp_search_server.py`) |
|---|---|---|
| Role | **owns** the books (source of truth) | keeps a **search index** of them |
| Storage | `books.json` | PostgreSQL table `books` (+ embeddings) |
| Tools | `search_books` (keyword), `catalog_stats`, `add_book` | `semantic_search` (meaning), `reindex` |
| Resources | `catalog://books`, `books://{id}` | — |

They are linked in three ways:

1. **Same identifiers.** `books.id` in Postgres *is* the catalog id (`b1`…`b17`). Every search result carries `id` and `uri: "books://b9"`. That URI is a resource of the *catalog* server, so a host or agent can follow it to get the authoritative record.
2. **The index reads the catalog through MCP.** With `CATALOG_MCP_URL` set, `ingest.py` and the `reindex` tool don't open the JSON file. They act as an **MCP client** of the catalog and read its `catalog://books` resource (`catalog.py`). The search side therefore works even when the catalog runs on another machine or in another container, which is how Docker runs it. Without `CATALOG_MCP_URL`, or if the catalog is unreachable, they read `../mcp-example/books.json` directly.
3. **Writes flow catalog → index.** `add_book` changes only the catalog. `reindex` re-reads it and makes the `books` table match it exactly: it upserts every book and deletes the ones that are gone. An agent connected to both servers does this on its own: *add_book → reindex → semantic_search finds the new book*. `tests/test_linked_servers.py` checks exactly that flow.

```
 host / agent ──tools/call add_book──────────► book-catalog ──writes──► books.json
      │                                             ▲
      ├──tools/call reindex──► book-search ──resources/read catalog://books──┘
      │                            └──► embeds + syncs PostgreSQL
      └──tools/call semantic_search──► book-search ──► [{"id": "b18", "uri": "books://b18", …}]
      └──resources/read books://b18──► book-catalog   (follow the link)
```

---

## 5. Files and data model

```
pgvector-example/
├── docker-compose.yml     # db, adminer, ingest, pgvector-search, rest-api, cli
├── Dockerfile             # image for the Python code (build arg EMBEDDER=hashing for a small one)
├── INSTALL-POSTGRES.md    # installing PostgreSQL + pgvector without Docker
├── db/init.sql            # CREATE EXTENSION vector; table books; HNSW + GIN indexes
├── catalog.py             # where the books come from: catalog MCP server or books.json
├── embeddings.py          # Embedder interface: OpenAI API (default), local model, or offline hashing
├── settings.py            # loads .env (this folder, then the repository root) for the scripts
├── db.py                  # psycopg connection with pgvector types registered
├── ingest.py              # embed the catalog + sync the books table
├── search.py              # semantic search CLI (+ topic filter, + EXPLAIN)
├── mcp_search_server.py   # MCP server "book-search": semantic_search, reindex (stdio or HTTP)
├── search_rest.py         # its REST interface at /api, same port (Swagger UI: /api/docs)
├── rest_api.py            # FastAPI: GET /api/search → MCP tools/call (an MCP client), serves web/
├── web/index.html         # search box page (plain HTML + fetch)
├── tests/                 # pytest: search, REST APIs, OpenAI embedder, the two linked servers
├── smoke_test.py          # checks the RUNNING stack end to end (see the top-level README §5.8)
├── requirements.txt       # psycopg, pgvector, numpy, openai, mcp, fastapi
├── requirements-local-model.txt  # optional: sentence-transformers (+ PyTorch) for EMBEDDER=sentence-transformers
├── requirements-dev.txt   # + pytest
└── .env.example           # connection settings, embedder, catalog source
```

There is no data folder: the books live in `../mcp-example/books.json`.

`db/init.sql`:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE books (
    id text PRIMARY KEY,               -- catalog id (b1…) = resource books://{id}
    title text NOT NULL, author text NOT NULL, year integer,
    topics text[] NOT NULL DEFAULT '{}', description text NOT NULL DEFAULT '',
    embedding vector(384) NOT NULL,    -- dimension MUST match the model
    embedder text NOT NULL DEFAULT '', -- which model made the vector (checked by search)
    indexed_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX books_embedding_hnsw ON books
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX books_topics_gin ON books USING gin (topics);   -- topics @> ARRAY['databases']
```

In Docker, this file runs automatically the **first** time the volume is created. If you change it later, wipe the volume (`docker compose down -v`) or apply it by hand: `docker compose exec -T db psql -U rag -d rag < db/init.sql`.

> PostgreSQL 18 images store data under `/var/lib/postgresql` (not `/var/lib/postgresql/data` as in ≤17), which is why the volume is mounted there.

---

## 6. The SQL behind the search

```sql
SET hnsw.ef_search = 40;
SELECT id, title, author, year, topics, description,
       embedding <=> $1 AS distance                -- $1 = query vector
FROM books
WHERE ($2::text IS NULL OR topics @> ARRAY[$2])    -- optional topic filter (GIN index)
ORDER BY embedding <=> $1                          -- ORDER BY distance + LIMIT => HNSW index
LIMIT $3;
```

The HNSW index is only used when:

1. you `ORDER BY <column> <op> <constant>` with the **same operator** as the index opclass;
2. there is a `LIMIT`;
3. the sort is ascending.

With only 17 rows the planner rightly prefers a sequential scan. `--explain` sets `enable_seqscan = off` to prove the index is usable:

```
Limit
  ->  Index Scan using books_embedding_hnsw on books
        Order By: (embedding <=> '[…query vector…]'::vector)
```

You can also query purely in SQL. For example, "books similar to *Learning SPARQL*":

```sql
SELECT id, title, embedding <=> (SELECT embedding FROM books WHERE id = 'b3') AS dist
FROM books WHERE id <> 'b3' ORDER BY dist LIMIT 3;
```

---

## 7. Browsing the database

- **Adminer**, a browser UI (Docker setups only): <http://localhost:8080>. Log in with System *PostgreSQL*, Server `db`, user/password/database `rag`. From there you can browse the `books` table, run the SQL above in **SQL command**, and inspect the indexes.
- **psql**: `docker compose exec db psql -U rag -d rag` (Docker) or `psql postgresql://rag:rag@localhost:5432/rag` (manual install). Then try `\dx` (extensions), `\d books` and `\di`.
- **GUI clients** (pgAdmin, DBeaver, DataGrip, the VS Code PostgreSQL extension): connect to `localhost:5432`, user `rag`, password `rag`. Vectors show up as text such as `[0.01,-0.03,…]`.
- **Docker Desktop**: the *Containers* view shows the services, with logs, an **Exec** terminal (run `psql` there) and the `pgdata` volume under *Volumes*.

---

## 8. The three embedders

| `EMBEDDER=` | What it is | Quality | Needs | Data leaves your machine? |
|---|---|---|---|---|
| `openai` (default) | OpenAI API, `text-embedding-3-small` (or `-large` via `OPENAI_EMBEDDING_MODEL`), asked for 384-d | strong semantic similarity, multilingual | `OPENAI_API_KEY`, network; no PyTorch | **yes**: book texts and every query |
| `sentence-transformers` | `all-MiniLM-L6-v2` run locally by PyTorch, 384-d | good semantic similarity | `requirements-local-model.txt` (PyTorch), one-off model download (~90 MB) | no |
| `hashing` | feature hashing of words and word pairs into 384 buckets | lexical only (shared words) | nothing, so it suits tests and CI | no |

All three write to the same `vector(384)` column. Each lives in `embeddings.py` behind one interface, `embed(texts) -> vectors`, so the rest of the code never knows which one is in use.

### 8.1 OpenAI embeddings

```bash
# .env at the repository root (copy .env.example): shared by the scripts, the agent and docker compose
OPENAI_API_KEY=sk-...
EMBEDDER=openai                                   # the default
OPENAI_EMBEDDING_MODEL=text-embedding-3-small     # text-embedding-3-large also works

python ingest.py          # Indexed 17 books from … with 'openai/text-embedding-3-small' in …s
python search.py "an app that keeps working without internet"
```

How it works (`OpenAIEmbedder` in `embeddings.py`):

```python
response = client.embeddings.create(model="text-embedding-3-small",
                                    input=texts,          # up to 256 texts per request
                                    dimensions=384)       # shorten to fit vector(384)
vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
```

- **Why `dimensions=384`?** The `text-embedding-3` models return 1536 (small) or 3072 (large) numbers by default. They are trained so that a shortened vector keeps most of its meaning, and the API's `dimensions` parameter does the shortening. So OpenAI vectors fit the same column and HNSW index as the local model, with no schema change. Older `text-embedding-ada-002` doesn't support it. To keep the full size instead, change `vector(384)` and `DIMENSIONS` (see below).
- **Cost:** `text-embedding-3-small` is priced at $0.02 per million tokens. The 17 books plus a few hundred queries come to a few thousand tokens, a fraction of a cent.
- **Where the key is needed:** in every process that embeds, which means `ingest.py`, `search.py` and the MCP server (`semantic_search`, `reindex`). The REST API and the catalog server don't embed anything. In Docker, Compose passes `OPENAI_API_KEY` to the `ingest`, `pgvector-search` and `cli` services. The agent's stdio mode forwards it to the search server.
- **Privacy:** every book description and every search query is sent to OpenAI. For data that must stay in-house, use the local model.

### 8.2 Never mix embedders

Vectors from different models live in unrelated spaces, so comparing them gives random results. That's why each row records the model that produced it, in the `embedder` column (`all-MiniLM-L6-v2`, `openai/text-embedding-3-small` or `hashing`). `search.py` and `semantic_search` check it before embedding the query, and refuse a mismatch:

```
EmbedderMismatchError: The index was built with 'hashing' but this search uses
'openai/text-embedding-3-small'. Set EMBEDDER to match, or re-run ingest.py (or the reindex tool) …
```

After switching `EMBEDDER`, re-index with `python ingest.py` or the `reindex` tool. The MCP server and `ingest.py` must use the same `EMBEDDER`. Each process creates its embedder once (`get_embedder` is cached), so the local model is loaded once and not on every search.

### 8.3 Other models

- Another local model with 384 dimensions, such as `BAAI/bge-small-en-v1.5`: pass its name to `SentenceTransformerEmbedder`.
- A different dimension, such as the full 1536 of `text-embedding-3-small`: change `vector(384)` in `init.sql` and `DIMENSIONS` in `embeddings.py`, then rebuild the database.
- Other hosted APIs (Voyage, Cohere, Mistral, Azure OpenAI…): add a class with the same `embed()` method. Azure OpenAI and other OpenAI-compatible servers often work as they are, by setting `OPENAI_BASE_URL`.

---

## 9. The search as an MCP server

`mcp_search_server.py` is the `book-search` MCP server. It has two tools:

| Tool | Annotations | What it does |
|---|---|---|
| `semantic_search(query, k=3, topic=None)` | read-only | Nearest books in embedding space; each result has `id`, `uri` (`books://{id}`), metadata and `similarity` |
| `reindex()` | idempotent, not read-only | Re-reads the catalog (MCP or file), re-embeds it and syncs the table; returns `{indexed_books, source}` |

Its `instructions` tell the host how the two servers fit together: use `semantic_search` for meaning, follow `uri` on the catalog server, and call `reindex` after `add_book`. Hosts show these instructions to the model.

It speaks both MCP transports:

```bash
# stdio: the host (or the Inspector) launches it as a subprocess
npx @modelcontextprotocol/inspector -e DATABASE_URL=postgresql://rag:rag@localhost:5432/rag \
    python mcp_search_server.py

# Streamable HTTP: http://localhost:8001/mcp (in Docker this is the pgvector-search service),
# plus REST: Swagger UI at http://localhost:8001/api/docs
CATALOG_MCP_URL=http://localhost:8000/mcp python mcp_search_server.py --transport http
claude mcp add --transport http book-search http://localhost:8001/mcp
claude mcp add --transport http book-catalog http://localhost:8000/mcp
```

With both servers registered in Claude Code (or Claude Desktop, VS Code…), ask:

- *"Find me a book about publishing data that other sites can link to, and show me its full record."* The host should call `semantic_search`, then read `books://b1` from the catalog.
- *"Add 'Web Accessibility Cookbook' by Manuel Matuzović (2024), about building pages everyone can use, and then find books about screen readers."* Here the host should call `add_book`, then `reindex`, then `semantic_search`.

For a stdio registration, a host doesn't inherit your shell environment. Put `DATABASE_URL`, `EMBEDDER` and, if wanted, `CATALOG_MCP_URL` in the server's `"env": {…}` block.

**REST interface.** Over HTTP, the same port also serves `/api` (`search_rest.py`), with **Swagger UI at <http://localhost:8001/api/docs>**: `GET /api/search?q=&k=&topic=` is `semantic_search` and `POST /api/reindex` is `reindex`. They call the same functions directly, without an MCP round trip. Embedder problems (mismatch, missing key) return **503** with the message. Compare with section 10: `rest_api.py` is a *separate* service that offers the same search by calling this server *through MCP*.

The HTTP server has no authentication. It is read-only apart from `reindex`, which is harmless. Keep it on localhost or a private Docker network. Its Host check accepts `localhost` plus the names in `MCP_ALLOWED_HOSTS`; Compose sets that to `pgvector-search`, so other containers can connect to `http://pgvector-search:8001/mcp`.

---

## 10. A search page and REST API on top of MCP

`web/index.html` is a page with a search box. It doesn't talk MCP itself: it calls a plain REST endpoint, and **that endpoint is the MCP client**.

```
 Browser  (web/index.html)
   │   GET /api/search?q=offline+app&k=3                 plain REST, JSON back
   ▼
 rest_api.py  (FastAPI, :8002)                         ── MCP client
   │   POST /mcp  initialize                    ┐
   │   POST /mcp  notifications/initialized     ├─ MCP = JSON-RPC 2.0 over Streamable HTTP
   │   POST /mcp  tools/call semantic_search    ┘
   ▼
 mcp_search_server.py  (book-search, :8001)            ── embeds the question
   │   SELECT … ORDER BY embedding <=> $1 LIMIT k
   ▼
 PostgreSQL + pgvector  (:5432)
```

Why put a REST layer in front of MCP? A browser page, mobile app or another backend usually wants a simple, cacheable `GET` with a fixed contract. MCP is designed for AI hosts: it has sessions, capability negotiation and tool discovery. The REST facade hides all of that behind one URL. It also stops the browser from reaching the MCP server directly, which means no CORS setup and no exposed tool list.

### 10.1 Do I need an OpenAI key, an `.env` file, LangChain or LangGraph?

**A key, yes, but no LLM, LangChain or LangGraph.** Nothing in this folder uses a large language model: the REST endpoint itself decides to call `semantic_search`. The only AI involved is the embedding model. By default the MCP server calls OpenAI's embeddings API for it, with the `OPENAI_API_KEY` from the root `.env`. The REST API itself never touches the key: it only talks MCP.

| What you want | What you need |
|---|---|
| The search page, the CLI, the MCP server | `OPENAI_API_KEY` in the root `.env`, for the processes that embed: `ingest.py`, `search.py`, the MCP server ([8.1](#81-openai-embeddings)). |
| The same without any key | `EMBEDDER=sentence-transformers` plus `requirements-local-model.txt` (local model, PyTorch) |
| An LLM that **writes an answer** from the retrieved books (a full RAG answer) | The same key (`OPENAI_API_KEY`), plus the OpenAI SDK or LangChain/LangGraph. |
| An agent where the **model decides** when to search, add or reindex | `../mcp-example/langchain-agent`: it already connects to *both* servers and uses the same key from the root `.env` for its LLM. It runs in the same virtualenv as everything else. |

### 10.2 The code: the whole MCP conversation in one function

```python
from mcp import Client

MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://localhost:8001/mcp")

async def call_semantic_search(query: str, k: int, topic: str | None, server=None):
    arguments = {"query": query, "k": k} | ({"topic": topic} if topic else {})
    async with Client(server or MCP_SERVER_URL) as client:            # 1. initialize + initialized
        result = await client.call_tool("semantic_search", arguments) # 2. tools/call
    if result.is_error:                                               # 3. session closed on exit
        raise RuntimeError(result.content[0].text)
    return (result.structured_content or {}).get("result", [])

@app.get("/api/search")
async def search(q: str = Query(min_length=1), k: int = Query(3, ge=1, le=10),
                 topic: str | None = None):
    try:
        hits = await call_semantic_search(q, k, topic)
    except Exception as exc:
        raise HTTPException(502, f"MCP server at {MCP_SERVER_URL} failed …") from exc
    return {"query": q, "k": k, "topic": topic, "results": hits}
```

(The real `rest_api.py` adds type hints, docstrings and a clearer 502 message.) Line by line:

1. **`async with Client(url)`** opens an MCP session over Streamable HTTP. The SDK sends `initialize`. The server replies with its name, protocol version and capabilities, and returns a session id in the `Mcp-Session-Id` header. Then the client sends `notifications/initialized`.
2. **`call_tool`** sends one JSON-RPC request. FastAPI has already validated `q`, `k` and `topic`, and they become the tool's `arguments`:
   ```json
   {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
    "params": {"name": "semantic_search", "arguments": {"query": "service workers and offline caching", "k": 1}}}
   ```
   The server answers, here as a Server-Sent Event. The same data comes back twice: as text for LLMs, and as `structuredContent` for programs. A tool that returns a list is wrapped as `{"result": [...]}`:
   ```json
   {"jsonrpc": "2.0", "id": 1, "result": {
     "content": [{"type": "text", "text": "{\n  \"id\": \"b9\",\n  \"uri\": \"books://b9\", …}"}],
     "structuredContent": {"result": [{"id": "b9", "uri": "books://b9", "title": "Progressive Web Apps",
                                       "author": "Jason Grigsby", "year": 2018,
                                       "topics": ["pwa", "web development", "offline"],
                                       "description": "Turning a website into an app…", "similarity": 0.1843}]},
     "isError": false}}
   ```
3. **Leaving the `async with` block** closes the session. FastAPI then returns `structuredContent.result` to the browser as ordinary JSON. Errors are mapped to HTTP status codes: an unreachable server or a failing tool becomes **502 Bad Gateway**, and an empty `q` becomes **422** from FastAPI's validation.

One session per request keeps the code minimal and stateless. A busy service would keep one session open for the application's lifetime, in FastAPI's `lifespan`, instead of repeating the handshake every time. Meanwhile the embedding model stays loaded in the MCP server process, so requests are fast.

The `server` parameter also accepts an MCP server *object* instead of a URL. `tests/test_rest_api.py` uses this to run the whole REST → MCP → SQL chain in-memory, without starting any server.

### 10.3 Run it

**Docker:** `docker compose up -d --build` already includes the `rest-api` service. Open <http://localhost:8002/>. Inside the Compose network it reaches the MCP server at `http://pgvector-search:8001/mcp`.

**Hybrid or manual install:** with the database running and the books indexed (section 2.4), use three terminals with the same virtualenv:

```bash
python mcp_search_server.py --transport http     # terminal 1: MCP server on :8001
python rest_api.py                               # terminal 2: REST API + page on :8002
curl "http://localhost:8002/api/search?q=an+app+that+works+offline&k=2"    # terminal 3
```

Then open <http://localhost:8002/> and search, or click one of the example queries. Expand *Last REST request and JSON response* to see exactly what the page sent and received. FastAPI also generates interactive API docs at <http://localhost:8002/docs>. If the MCP server is down, the API answers `502` with a hint instead of hanging.

---

## 11. Tests

```bash
pytest -q          # 27 passed (without a database: 13 passed, 14 skipped)
```

The tests use the offline `hashing` embedder, and a fake OpenAI client, so no key or network is needed. They re-index `../mcp-example/books.json` before each test. They check:

- **OpenAI embedder**: requests ask for 384 dimensions in batches; vectors are normalised and kept in input order; a missing key gives a clear error; indexing and searching work end to end; searching an OpenAI-built index with another embedder is refused, and the MCP client receives that message (`ToolError`);

- **search**: ranking order, catalog links (`books://b3`), the topic filter, and that the index mirrors the catalog, deletions included;
- **REST API**: the whole chain through an in-memory MCP session, plus the 422 and 502 errors;
- **linked servers**: `add_book` on the real catalog server, then a reindex that reads the catalog *through MCP*, then `semantic_search` finds the new book, and its `uri` resolves on the catalog.

---

## 12. Scaling and production notes

- **Build indexes after bulk loads** for speed. Raise `maintenance_work_mem` (e.g. `SET maintenance_work_mem = '2GB'`) and use `max_parallel_maintenance_workers` for parallel HNSW builds. In Docker, give the container enough shared memory (`shm_size: 1g`) for parallel builds.
- **Chunk long texts.** One vector per book works here because descriptions are short. For full chapters, split the text into chunks of a few hundred tokens with some overlap, and store one row per chunk with a `book_id` foreign key. A single vector for a whole book blurs its meaning.
- **Hybrid search**: combine vector similarity with Postgres full-text search (`tsvector` + `ts_rank`) and merge the rankings, e.g. with reciprocal rank fusion. This catches exact terms such as author names or ISBNs, which embeddings miss.
- **Incremental indexing**: `reindex` re-embeds everything, which is fine for 17 books. For large catalogs, embed only new or changed books (compare `indexed_at` with an `updated_at` in the catalog), or let the catalog publish change events.
- **Storage**: `halfvec(384)` (pgvector ≥ 0.7) halves memory using 16-bit floats with negligible recall loss. `bit` + `binary_quantize()` enables tiny re-ranking indexes.
- **Filtered queries** with selective `WHERE` clauses: enable iterative scans (`SET hnsw.iterative_scan = relaxed_order`, pgvector ≥ 0.8), or add a partial index per topic.
- **Keep pgvector updated**: pin a specific image tag (`0.8.2-pg18`, not just `pg18`) and read the changelog before upgrading.

---

## 13. Troubleshooting

| Symptom | Fix |
|---|---|
| `relation "books" does not exist` | The database was created by an older version of this example, which had a `documents` table. Docker: `docker compose down -v && docker compose up -d`. Manual install: `psql … -f db/init.sql`. |
| `type "vector" does not exist` | The extension isn't enabled in *this* database: as a superuser, `CREATE EXTENSION vector;` in `rag`. |
| `extension "vector" is not available` | Manual install: pgvector isn't installed for this Postgres version. See [INSTALL-POSTGRES.md](INSTALL-POSTGRES.md#5-troubleshooting). |
| `permission denied to create extension "vector"` | Only a superuser can enable it (Docker does this for you). See INSTALL-POSTGRES.md, step 3. |
| `expected 384 dimensions, not 768` | The model doesn't match the column. Change one of them and re-index. |
| A book added with `add_book` isn't found | The index hasn't been rebuilt yet. Call the `reindex` tool, or run `python ingest.py`. |
| `Indexed … from file … (MCP server at … not reachable: ConnectError)` | `CATALOG_MCP_URL` is set but the catalog isn't running, so the file was used. Fine locally; start `../mcp-example/server.py --transport http` to read it through MCP. |
| `init.sql` changes ignored (Docker) | It only runs on an empty volume: `docker compose down -v && docker compose up -d`. |
| `connection refused` on 5432 | Wait for `healthy` (`docker compose ps`), or start the manual server. |
| `port is already allocated` / `address already in use` on 5432 | Another Postgres is running. Stop it, or use another host port: `POSTGRES_PORT=5433 docker compose up -d`, with `DATABASE_URL=postgresql://rag:rag@localhost:5433/rag`. |
| `ingest` exits with an error in Docker | `docker compose logs ingest`. Usually the OpenAI key is missing: start from the repository root (Compose then reads the root `.env`), or use `--env-file ../.env` here. With `EMBEDDER=sentence-transformers`, it may be a failed model download. |
| `CERTIFICATE_VERIFY_FAILED … self-signed certificate in certificate chain` / *Cannot verify OpenAI's HTTPS certificate* | Your network re-signs HTTPS (proxy or antivirus): add its root certificate to the repository's `certs/` folder ([certs/README.md](../certs/README.md)). |
| `EmbedderMismatchError: The index was built with '…' but this search uses '…'` | Set `EMBEDDER` to the one the index was built with, or re-index with the new one ([8.2](#82-never-mix-embedders)). |
| `EMBEDDER=openai needs OPENAI_API_KEY` | `cp .env.example .env` at the repository root and set the key, or export it. In Docker, start from the root (or `--env-file ../.env`). |
| `EMBEDDER=sentence-transformers needs the local model` | `pip install -r requirements-local-model.txt` (CPU-only PyTorch first), or go back to `EMBEDDER=openai`. |
| `openai.AuthenticationError` / `RateLimitError` | Invalid key, or no API credit. API billing is separate from a ChatGPT subscription. |
| Hugging Face download blocked | Use `EMBEDDER=openai` or `EMBEDDER=hashing`, or pre-download the model and set `HF_HUB_OFFLINE=1`. |
| Search page shows `Error: … MCP server … failed (ConnectError …)` | The REST API can't reach the MCP server. Start `python mcp_search_server.py --transport http`, or set `MCP_SERVER_URL` to where it runs. |
| First `docker compose up --build` is slow with `EMBEDDER=sentence-transformers` | Expected: it installs PyTorch (CPU) and downloads the model once. Later starts reuse the image. |

## References

- pgvector: <https://github.com/pgvector/pgvector>, Docker image `pgvector/pgvector`
- pgvector-python (psycopg, SQLAlchemy, Django adapters): <https://github.com/pgvector/pgvector-python>
- Sentence Transformers: <https://sbert.net>
- MCP Python SDK: <https://github.com/modelcontextprotocol/python-sdk>
- HNSW paper: Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs* (2016)
