# MCP and pgvector: two linked MCP servers over one book catalog

This repository is a hands-on tour of how LLM applications reach data and tools, built around **one domain**: a small catalog of 17 books. It is also the reference solution of the course exercise: see [The exercise](#the-exercise-build-your-own-llm-ready-application-with-mcp-and-semantic-search).

1. **`mcp-example/`**: the **Book Catalog MCP server** *owns* the books, stored in `books.json`. It offers keyword search, statistics and `add_book` as **tools**, the catalog as **resources** (`catalog://books`, `books://{id}`) and a **prompt**. It also shows every way to connect to an MCP server: the Inspector, a browser client, Claude/VS Code, ChatGPT, LangChain/LangGraph and Docker.
2. **`pgvector-example/`**: the **Book Search MCP server** indexes the *same* books as embeddings in **PostgreSQL + pgvector** and finds them **by meaning**. It reads the catalog through the first server, and every result links back to it as `books://{id}`. A **REST API with a search page** sits in front of it.

Together they show the two halves of most LLM apps: **how a model reaches tools and data** (MCP) and **how it finds the right item in your data** (vector search).

Each server is a small **microservice with two interfaces on the same port**: **MCP** at `/mcp` for AI hosts and agents, and **REST + OpenAPI** at `/api` for ordinary programs, with **Swagger UI** at `/api/docs` (<http://localhost:8000/api/docs> and <http://localhost:8001/api/docs>). Both interfaces call the same Python functions, so they always agree. See [5.9](#59-rest-apis-and-swagger-ui-of-both-microservices).

```mermaid
flowchart LR
  subgraph clients["Clients"]
    AI["AI host / agent<br/>Claude, VS Code, ChatGPT,<br/>Inspector, LangChain/LangGraph"]
    SW["Swagger UI / curl /<br/>any HTTP program"]
    PAGE["Browser search page"]
  end

  subgraph CAT["book-catalog :8000 (mcp-example)"]
    CMCP["/mcp: MCP JSON-RPC<br/>tools: search_books, catalog_stats, add_book<br/>resources: catalog://books, books://{id}"]
    CREST["/api: REST + Swagger UI at /api/docs<br/>GET /books, /books/{id}, /books/search, /stats<br/>POST /books"]
    JSON[("books.json<br/>source of truth")]
  end

  subgraph SRCH["book-search :8001 (pgvector-example)"]
    SMCP["/mcp: MCP JSON-RPC<br/>tools: semantic_search, reindex"]
    SREST["/api: REST + Swagger UI at /api/docs<br/>GET /search, POST /reindex"]
  end

  PG[("PostgreSQL + pgvector :5432<br/>books + embeddings")]
  RAPI["rest_api.py :8002<br/>REST facade, an MCP client"]

  AI -- MCP --> CMCP
  AI -- MCP --> SMCP
  SW -- REST --> CREST
  SW -- REST --> SREST
  PAGE -- REST --> RAPI
  RAPI -- "MCP: semantic_search" --> SMCP

  CMCP --> JSON
  CREST --> JSON
  SMCP -- "ingest / reindex read catalog://books via MCP" --> CMCP
  SMCP --> PG
  SREST --> PG
  SMCP -. "each result links books://{id}" .-> CMCP
```

How the two microservices depend on each other:

- **book-catalog owns the data.** Books are added only there (`add_book`, or `POST /api/books`).
- **book-search keeps a copy as embeddings.** On `ingest` / `reindex` (or `POST /api/reindex`) it reads the catalog **through book-catalog's MCP resource `catalog://books`**. If the catalog isn't reachable, it reads `books.json` instead.
- **Results point back.** Every search result carries the catalog id and `uri: books://{id}`, which opens the book on book-catalog (`books://{id}` over MCP, or `GET /api/books/{id}` over REST).
- **After a write, re-index.** A new book is invisible to semantic search until `reindex` runs.

Everything runs with the **latest MCP Python SDK (2.3)** in **one Python virtualenv**, or entirely in Docker.

**Contents:** [The exercise](#the-exercise-build-your-own-llm-ready-application-with-mcp-and-semantic-search) · [1. Choose how to run it](#1-choose-how-to-run-it) · [2. Docker](#2-option-a-everything-in-docker) · [3. Hybrid](#3-option-b-hybrid-database-in-docker-python-on-your-machine) · [4. No Docker](#4-option-c-no-docker-at-all) · [5. Testing every part](#5-testing-every-part) · [6. Tools and approaches](#6-tools-and-approaches-used-in-the-examples) · [7. Learning path](#7-suggested-learning-path) · [8. Layout](#8-repository-layout) · [9. Problems](#9-common-problems)

---

## The exercise: build your own LLM-ready application with MCP and semantic search

This repository is the **reference solution** for the course exercise. Read this section first; the rest of the README shows how the reference does each part, so you can run it, test it and compare.

### What you have to build

Pick a domain of your own (films, recipes, research papers, museum artworks, university courses…). **The book catalog may not be reused.** Then build the same architecture as this repository, renamed for your domain (`items` below stands for your films, recipes, etc.):

```mermaid
flowchart LR
  U["User"] --> H["LLM agent<br/>(LangChain / LangGraph + OpenAI)"]
  U --> P["HTML search page"]
  P -- "REST: GET /api/search" --> R["FastAPI endpoint<br/>(an MCP client)"]
  H -- MCP --> C
  H -- MCP --> S
  R -- MCP --> S
  subgraph C["1. Catalog MCP server"]
    CT["tools: keyword search, stats, add_item<br/>resources: catalog://items, items://{id}<br/>prompt: one template"]
  end
  subgraph S["2. Semantic search MCP server"]
    ST["tools: semantic_search, reindex"]
  end
  C --> J[("items.json")]
  S -- "reindex reads catalog://items via MCP" --> C
  S --> PG[("PostgreSQL + pgvector<br/>items + embeddings, HNSW index")]
  S -. "results carry items://{id}" .-> C
```

| Part | What to build | Requirements | Where the reference does it |
|---|---|---|---|
| **1. Catalog MCP server** | The server that **owns** the data, kept in a JSON file | MCP Python SDK 2.x. Three **tools**: keyword search, statistics, `add_<item>`. `add_<item>` rejects bad input with `ToolError`. Two **resources**: the whole collection (`catalog://items`) and one item (`items://{id}`). One **prompt** | `mcp-example/server.py` |
| **2. Semantic search MCP server** | A second server that finds items **by meaning** | Embeddings with OpenAI `text-embedding-3-small`, shortened to **384 dimensions**, stored in PostgreSQL + pgvector under an **HNSW** index. At least one **metadata filter** in SQL (e.g. topic, genre, year) | `pgvector-example/mcp_search_server.py`, `search.py`, `db/init.sql` |
| **3. The link between them** | The two servers must work on the *same* items | `semantic_search` returns each item's **id** and its **`items://{id}` URI**, so a client can open it on the catalog. `reindex` re-reads the catalog **through MCP** and leaves the index exactly in sync, **removals included** | `pgvector-example/catalog.py`, `ingest.py`, §[6.4](#64-how-the-two-servers-are-linked) |
| **4. REST endpoint + search page** | Access for ordinary web apps, with no LLM | A minimal **FastAPI** endpoint that is an **MCP client** of the search server, plus an HTML page. Bad input → **422**; search server down → **502** | `pgvector-example/rest_api.py`, `web/index.html` |
| **5. Agent** | An LLM that decides which tools to call | **LangChain/LangGraph** agent connected to **both** servers. It asks a human before **non-idempotent writes**, deciding from the tools' **MCP annotations** (not from a hard-coded tool name) | `mcp-example/langchain-agent/` (`needs_approval` in `agent_langgraph.py`) |
| **6. Packaging, tests, docs** | A project anyone can run and check | See *Deliverable* below | `docker-compose.yml`, `tests/`, `smoke_test.py`, this README |

*Optional extension:* give each MCP server a REST interface with Swagger UI on the same port, as in §[5.9](#59-rest-apis-and-swagger-ui-of-both-microservices).

### Deliverable: a Git repository that…

- [ ] **starts with one command**, `docker compose up -d --build`;
- [ ] reads every setting, including the **single `OPENAI_API_KEY`**, from a root **`.env`**, documented in **`.env.example`** (never commit `.env`);
- [ ] also runs **without Docker** in **one shared virtualenv**;
- [ ] has a README with an **architecture diagram** and, for **every component** (search page, REST API, both MCP endpoints, Inspector, database), a concrete **test command and its expected output** (like [section 5](#5-testing-every-part));
- [ ] has **automated tests** (pytest) that need **no network and no API key**: in-memory MCP sessions and a fake embeddings client. They cover the keyword and semantic tools, the REST errors (422, 502) and the linked flow **add → reindex → semantic search → follow the URI**;
- [ ] has a **smoke test** script that checks the running stack end to end (like `pgvector-example/smoke_test.py`);
- [ ] includes a **short written comparison** of keyword vs semantic search on **five queries of your choice**: what each returned, and why.

### How it is assessed

| Criterion | What we look for |
|---|---|
| MCP primitives | The right primitive for each job (tools act, resources expose data, prompts are templates); typed **structured output**; correct **annotations**; errors reported with `ToolError` |
| Vector search quality | A sensible **text to embed** per item; working **filters** (and an answer to "what if the filter leaves fewer than k rows?"); the HNSW index **proved with `EXPLAIN`**; a **guard against mixing embedders** |
| Link integrity | Same ids on both sides; URIs that resolve; `reindex` that also removes deleted items |
| Agent | Approval logic driven by annotations, and actually enforced before writes |
| Reproducibility and docs | One-command start, tests pass offline, every component has a test with expected output |
| Analysis | The five-query keyword vs semantic comparison |

### Suggested milestones

1. Choose the domain and write `items.json` (15–20 items, each with a 1–2 sentence description: that's what the embeddings will "understand").
2. Catalog server; test it with the Inspector and in-memory pytest sessions.
3. Database schema, ingestion and a search CLI; check the plan with `EXPLAIN`.
4. Search MCP server with `semantic_search` and `reindex`; prove the link (add → reindex → search → follow the URI).
5. REST endpoint and page; then the agent with approval.
6. Docker Compose, `.env.example`, smoke test, README, and the five-query comparison.

### Concepts you need, in one line each

**LLM applications**

- **LLM (large language model):** a model that generates text from a prompt. On its own it only knows its training data and can't act.
- **Tool calling (function calling):** the LLM is given tool names, descriptions and JSON Schemas, and may answer with a request to call one; *your* code runs it and sends back the result.
- **Agent:** a loop of *LLM decides → tool runs → LLM reads the result*, repeated until it can answer (the **ReAct** pattern).
- **RAG (retrieval-augmented generation):** retrieve the most relevant data first (here, with semantic search), then give it to the LLM so it answers from *your* data.

**MCP (Model Context Protocol)**

- **MCP:** an open standard for connecting AI applications to tools and data. Write a server once; any MCP host (Claude, VS Code, ChatGPT, your agent) can use it.
- **Host, client, server:** the *host* is the AI app; inside it, one *client* per connection talks to one *server*, which offers capabilities.
- **JSON-RPC 2.0:** the message format: requests with a `method` and `params` (`tools/list`, `tools/call`, `resources/read`…), and responses with a `result` or an `error`.
- **Transports:** **stdio** (the host starts the server as a subprocess and talks over stdin/stdout) or **Streamable HTTP** (POST to one URL such as `/mcp`, with an `Mcp-Session-Id` header).
- **Tools:** functions the *model* may call (search, add). They can change things.
- **Resources:** read-only data addressed by URI (`catalog://items`, `items://{id}`), loaded by the *application*; ideal for linking servers.
- **Prompts:** reusable, parameterised prompt templates the *user* picks.
- **Structured output:** a tool returns typed JSON (from a Pydantic model) in `structuredContent`, not just text.
- **Annotations:** hints about a tool's behaviour: `readOnlyHint`, `idempotentHint` (repeating it is harmless), `destructiveHint`. Hosts use them to decide when to ask the user.
- **`ToolError`:** an error whose message the model is allowed to see (e.g. "already in the catalog"), so it can fix its request.
- **MCP Inspector:** the official web UI for browsing and calling any MCP server.

**Semantic search**

- **Keyword search:** matches the words you typed; fails on synonyms and paraphrases.
- **Embedding:** a fixed-length list of numbers (here 384) that represents the *meaning* of a text; similar meanings give nearby vectors.
- **Embedding model:** the model that computes them (`text-embedding-3-small`). Its `dimensions` parameter shortens the vectors so they fit the column.
- **Cosine distance / similarity:** how far apart two vectors *point*, ignoring their length; pgvector's `<=>` operator (0 = same meaning, 1 = unrelated). Similarity = 1 − distance. All the operators: [6.5](#65-distance-operators-what--means).
- **pgvector:** a PostgreSQL extension that adds the `vector` type, distance operators and vector indexes, so vectors live next to ordinary columns and SQL filters.
- **ANN index (HNSW):** an *approximate nearest-neighbour* index that finds close vectors without comparing against every row. HNSW is a layered graph of neighbours searched like express and local trains; it needs no training step. How it works, its knobs (`m`, `ef_construction`, `ef_search`) and its pitfalls with filters: [6.5](#66-vector-indexes-how-hnsw-finds-the-nearest-books-fast).
- **Recall:** for an approximate index, the share of the true nearest neighbours it actually returns; the price paid for speed.
- **Metadata filter:** an ordinary SQL condition (e.g. `topics @> ARRAY['databases']`) combined with the vector ranking; a **GIN** index keeps array filters fast.
- **`EXPLAIN`:** shows the plan PostgreSQL will use; proof that the query really uses the HNSW index.
- **Indexing / reindex:** computing and storing the embeddings. The index is a *copy*, so it must be re-synced after changes.
- **Embedder mismatch:** vectors from different models aren't comparable; storing the model's name and checking it before searching prevents meaningless results.

**Web APIs**

- **REST:** resources at URLs, used with HTTP methods (GET reads, POST creates) and status codes.
- **HTTP 422 / 502:** 422 = the request is invalid (e.g. an empty query); 502 = bad gateway, the service behind the API (here, the MCP server) failed.
- **FastAPI:** a Python web framework that validates requests from type hints.
- **OpenAPI / Swagger UI:** a standard machine-readable description of a REST API, and the web page that lets you read and try it.
- **REST facade over MCP:** a REST endpoint that is itself an MCP client: ordinary apps get a fixed HTTP contract, and the MCP server stays unchanged.

**Agents in practice**

- **LangChain:** a framework of building blocks for LLM apps; `create_agent` gives a ready-made tool-calling loop.
- **LangGraph:** agents as explicit graphs of nodes and edges, with state, **checkpoints** (memory between turns) and **interrupts** (pause for a human).
- **Human-in-the-loop approval:** the graph pauses before a risky tool call and resumes only after a "yes".
- **MCP → LangChain bridge:** code that turns MCP tools into LangChain tools (`mcp_langchain.py`), carrying the annotations along.

**Engineering**

- **Docker / Docker Compose:** containers package each service with its dependencies; Compose starts them all, on one network, with one command.
- **`.env` / `.env.example`:** settings and secrets kept out of the code; the example file documents every variable with safe values.
- **Virtualenv:** an isolated set of Python packages for one project.
- **pytest, in-memory MCP session:** tests connect the client straight to the server object, without starting any process or port.
- **Fake embeddings client:** a stand-in for the OpenAI API in tests, so they run offline, for free and deterministically.
- **Smoke test:** a quick end-to-end check of the *running* system: every service answers and the pieces work together.

The technologies themselves (versions, what they're used for, where they appear in the code) are listed in [6.1](#61-the-building-blocks).

---

## 1. Choose how to run it

| | **A. Everything in Docker** | **B. Hybrid** | **C. No Docker** |
|---|---|---|---|
| Database | container | container | PostgreSQL + pgvector installed by hand ([guide](pgvector-example/INSTALL-POSTGRES.md)) |
| Python code | containers | one virtualenv on your machine | one virtualenv on your machine |
| You need | Docker Desktop (or Engine + Compose v2.20+) + an OpenAI API key | Docker + Python 3.10+ + an OpenAI API key | Python 3.10+; admin rights to install Postgres; an OpenAI API key |
| Good for | a quick demo, no installs | **working on the code** (recommended for the course) | machines without Docker |

Node.js 22+ is optional in every setup. It's only needed to run the MCP Inspector outside Docker (`npx @modelcontextprotocol/inspector`).

### 1.1 Configuration: copy `.env.example` once, at the root

**One copy is enough.** For every setup in this README (Docker, hybrid or no Docker) you create **one** file, at the repository root, and change **one** line in it:

```bash
cp .env.example .env        # PowerShell: Copy-Item .env.example .env
# then edit .env:  OPENAI_API_KEY=sk-...   (your key)
```

Leave the other `.env.example` files alone unless you need what they change (table below). Every component finds the root `.env` by itself:

| Who | How it reads the root `.env` |
|---|---|
| `docker compose`, **started from the repository root** | fills in `${OPENAI_API_KEY}`, `${EMBEDDER}`… in *all* the included compose files and passes the values to the containers |
| pgvector scripts (`ingest.py`, `search.py`), the book-search MCP server, the REST API, `smoke_test.py` | `pgvector-example/settings.py` loads it when they start |
| the LangChain/LangGraph agent | `mcp-example/langchain-agent/mcp_config.py` loads it |
| the book-catalog server, the web clients | need nothing from it: they never call OpenAI |

What the key is used for:

| Use | Model (setting) | Who calls it |
|---|---|---|
| **Embeddings**: turning books and questions into vectors for the semantic search | `text-embedding-3-small` (`OPENAI_EMBEDDING_MODEL`) | `ingest.py`, `search.py`, the book-search MCP server (`semantic_search`, `reindex`) |
| **LLM**: the model that decides which tools to call | `gpt-5.4-mini` (`OPENAI_MODEL`) | the LangChain/LangGraph agent |

Get a key at <https://platform.openai.com/api-keys>; API billing is separate from a ChatGPT subscription.

**The other three `.env.example` files are optional overrides.** Copy one (into a `.env` in the *same* folder) only for the case in its row:

| Template | Copy it only if you want to… | Note |
|---|---|---|
| `pgvector-example/.env.example` | use another Postgres port (e.g. 5433) or `DATABASE_URL`, or run `docker compose` from that folder | its values win over the root `.env` for the Python scripts |
| `mcp-example/.env.example` | **secure or publish the catalog server**: API keys, OAuth, CORS, a public URL (`mcp-example` §5) | its template turns on `MCP_AUTH=apikey`. Then the clients need that key too, see below |
| `mcp-example/langchain-agent/.env.example` | give the agent a different key or model, `stdio` transport, or other server URLs | its values win over the root `.env` for the agent |

**The one case with two files: protecting the catalog with an API key.** The server and its clients are configured in different places:

- **Server side**, in `mcp-example/.env` (the catalog reads only this file, locally and in Docker): `MCP_AUTH=apikey` and `MCP_API_KEYS=<key>`.
- **Client side**, in the root `.env`, with the **same** `<key>`: `MCP_API_KEY=<key>` for the agent and `CATALOG_MCP_API_KEY=<key>` for the book-search server (`ingest`/`reindex`) and the smoke test.

**Precedence** (first wins): variables exported in your shell → the `.env` in the component's own folder → the root `.env`.

**Two warnings:**

- Run `docker compose` **from the repository root**. Started from a sub-folder, Compose looks for `.env` in *that* folder and the key arrives empty (unless you add `--env-file ../.env`).
- `.env` holds your key. Never commit it or share it, **including copies** made by a file manager such as `- copia.env`. `.gitignore` excludes `*.env`, but delete stray copies before zipping the project for anyone.

**No key?** Set `EMBEDDER=sentence-transformers` in `.env` to compute embeddings locally with an open-weight model. This needs PyTorch: `pip install -r pgvector-example/requirements-local-model.txt`. Everything then works without OpenAI except the agent.

---

## 2. Option A: everything in Docker

From this folder (the repository root):

```bash
cp .env.example .env             # set OPENAI_API_KEY (embeddings + agent LLM)
docker compose up -d --build     # first build: a few minutes
docker compose ps                # wait for db "healthy" and ingest "exited (0)"
```

| Open | What it is | Test it |
|---|---|---|
| <http://localhost:8000/api/docs> | **Swagger UI of book-catalog**: its REST API (books, keyword search, stats, add a book) | [5.9](#59-rest-apis-and-swagger-ui-of-both-microservices) |
| <http://localhost:8001/api/docs> | **Swagger UI of book-search**: its REST API (semantic search, re-index) | [5.9](#59-rest-apis-and-swagger-ui-of-both-microservices) |
| <http://localhost:8002/> | **Semantic book search page**. Its REST API (`/api/search`, docs at `/docs`) is an MCP client of book-search | [5.1](#51-search-page-and-rest-api--httplocalhost8002) |
| <http://localhost:8000/> | Book Catalog **web client**: lists tools, builds forms, shows every JSON-RPC message | [5.2](#52-book-catalog-web-client--httplocalhost8000) |
| <http://localhost:6274> | **MCP Inspector**. Open the link with the token from `docker compose logs inspector`, choose *Streamable HTTP*, and connect to `http://book-catalog:8000/mcp` or `http://pgvector-search:8001/mcp` | [5.3](#53-mcp-inspector--httplocalhost6274) |
| <http://localhost:8080> | **Adminer** (database UI). System *PostgreSQL*, server `db`, user/password/database `rag` | [5.4](#54-adminer--httplocalhost8080) |
| `http://localhost:8000/mcp` | book-catalog MCP endpoint, for Claude Code, VS Code, curl… | [5.5](#55-book-catalog-mcp-endpoint--httplocalhost8000mcp) |
| `http://localhost:8001/mcp` | book-search MCP endpoint | [5.6](#56-book-search-mcp-endpoint--httplocalhost8001mcp) |
| `localhost:5432` | PostgreSQL + pgvector (`rag` / `rag` / `rag`) | [5.7](#57-postgresql--pgvector--localhost5432) |

To check everything at once, use the smoke test in [5.8](#58-everything-at-once-the-smoke-test).

In Docker, the `ingest` job and the `reindex` tool read the books **through the book-catalog MCP server** (`http://book-catalog:8000/mcp`), not from a shared file.

Things to try:

```bash
# semantic search from the command line
docker compose run --rm cli search.py "an app that keeps working without internet"

# give both servers to Claude Code, then ask it to find, add and re-find books
claude mcp add --transport http book-catalog http://localhost:8000/mcp
claude mcp add --transport http book-search http://localhost:8001/mcp

# an OpenAI model using both servers through LangChain (same key, from .env)
docker compose run --rm agent agent_langchain.py "I want to learn how to publish data other sites can link to"
```

Stop with `docker compose down`. Add `-v` to also delete the database and Inspector volumes. Use `-v` once if you ran an earlier version of these examples.

**Variants:**

- `EMBEDDER=sentence-transformers docker compose up -d --build` computes embeddings with the local model instead of OpenAI. It needs no key, but the image grows to ~1 GB because of PyTorch.
- `EMBEDDER=hashing docker compose up -d --build` works fully offline without any model, but the search is only lexical.
- `MCP_ALLOWED_HOSTS='*' docker compose --profile public up -d --build` adds a Cloudflare tunnel, giving a public HTTPS URL for ChatGPT. Read `mcp-example` section 5 first.
- Each example also runs on its own: `cd mcp-example && docker compose up --build`, or `cd pgvector-example && docker compose up -d --build`. The second one falls back to reading `mcp-example/books.json`.

The Book Catalog in Docker starts **without authentication**, reachable only from your machine. Its log warns about this; the warning is expected here, because Compose publishes the port on `127.0.0.1` only. To require an API key, copy `mcp-example/.env.example` to `mcp-example/.env` before starting. Then export the same key as `CATALOG_MCP_API_KEY`, for the indexer, and as `MCP_API_KEY`, for the agent.

---

## 3. Option B: hybrid (database in Docker, Python on your machine)

**One virtualenv for everything**, at the repository root. The root `requirements.txt` combines the lists of the three folders.

```bash
python -m venv .venv
source .venv/bin/activate                     # Windows PowerShell: .venv\Scripts\Activate.ps1
                                              # (if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)
pip install -r requirements.txt               # no PyTorch: embeddings come from OpenAI
cp .env.example .env                          # set OPENAI_API_KEY
```

Then start the pieces, each in its own terminal with the virtualenv active:

```bash
# 1) the database
cd pgvector-example && docker compose up -d db adminer

# 2) book-catalog: MCP on /mcp, REST + Swagger UI on http://localhost:8000/api/docs, web client on /
cd mcp-example && python server.py --transport http

# 3) index the books (read through the catalog server), then search
cd pgvector-example
CATALOG_MCP_URL=http://localhost:8000/mcp python ingest.py      # PowerShell: $env:CATALOG_MCP_URL="http://localhost:8000/mcp"
python search.py "how do I query a knowledge graph?"

# 4) book-search (MCP on /mcp, REST + Swagger UI on http://localhost:8001/api/docs),
#    then the REST facade + search page (http://localhost:8002/)
CATALOG_MCP_URL=http://localhost:8000/mcp python mcp_search_server.py --transport http
python rest_api.py

# 5) optional: the agent (uses the same OPENAI_API_KEY from .env)
cd mcp-example/langchain-agent && python agent_langgraph.py --prompt "semantic web"
```

Quick checks without starting anything: `cd mcp-example && python client.py` runs the catalog over stdio. `pytest -q` in each folder runs the tests: 18 in `mcp-example`, 4 in `langchain-agent` and 27 in `pgvector-example`. Tests that need the database are skipped when it isn't running.

Details in [mcp-example/README.md](mcp-example/README.md), [pgvector-example/README.md](pgvector-example/README.md) and [langchain-agent/README.md](mcp-example/langchain-agent/README.md).

## 4. Option C: no Docker at all

The MCP example never needed Docker. For PostgreSQL and pgvector, follow **[pgvector-example/INSTALL-POSTGRES.md](pgvector-example/INSTALL-POSTGRES.md)** (Linux, macOS, Windows or from source). Create the `rag` user and database and apply `db/init.sql`. Then continue with Option B, skipping step 1.

---

## 5. Testing every part

Each subsection matches one row of the URL table in [section 2](#2-option-a-everything-in-docker), and gives a test you can run and what you should see. The examples work for Docker and for the hybrid setup; in hybrid mode, start the servers as in [section 3](#3-option-b-hybrid-database-in-docker-python-on-your-machine).

**Shells:** commands are shown for bash (Linux, macOS, Git Bash). In PowerShell, use `curl.exe` instead of `curl`, write each command on one line, and use `Invoke-RestMethod` where shown. If you changed `POSTGRES_PORT` (e.g. to 55432 because 5432 was blocked), use that port wherever `5432` appears below.

**Expected values:** similarity scores depend on the embedder (OpenAI, local model or hashing), so the examples check *which* books come back, not exact numbers. The query `SPARQL query language for RDF graphs` should return *Learning SPARQL* (`b3`) first with any embedder.

### 5.1 Search page and REST API — <http://localhost:8002/>

**In the browser:**

1. Open <http://localhost:8002/>, type `SPARQL query language for RDF graphs` and press **Search**. The first card should be *Learning SPARQL — Bob DuCharme · 2013 · sparql, rdf, semantic web · similarity … · books://b3*.
2. Click the example links (*works offline*, *holiday reading*…). With OpenAI or the local model, *works offline* should put *Progressive Web Apps* first.
3. Type `databases` in the *topic* box and search for `storing data reliably`. Only *PostgreSQL: Up and Running* and *Designing Data-Intensive Applications* can appear.
4. Expand **Last REST request and JSON response** to see the exact `GET /api/search?...` and the JSON that came back.
5. Open <http://localhost:8002/docs> (FastAPI's Swagger UI), expand `GET /api/search`, click **Try it out**, enter a query and **Execute**.

**From the command line:**

```bash
curl "http://localhost:8002/api/search?q=SPARQL+query+language+for+RDF+graphs&k=2"
# {"query": "...", "k": 2, "topic": null,
#  "results": [{"id": "b3", "uri": "books://b3", "title": "Learning SPARQL", ..., "similarity": ...}, {...}]}

curl "http://localhost:8002/api/search?q=storing+data&topic=databases"     # only books with topic "databases"
curl -i "http://localhost:8002/api/search?q="                              # HTTP/1.1 422: validation error
```

```powershell
Invoke-RestMethod "http://localhost:8002/api/search?q=SPARQL query language for RDF graphs&k=2" |
  Select-Object -ExpandProperty results | Format-Table id, title, similarity
```

**What a failure means:**

- `HTTP 502` with *MCP server at … failed (ConnectError …)*: the REST API is up, but book-search (5.6) is not.
- `EmbedderMismatchError` in the 502 detail: the index was built with another embedder. Re-index (5.6, `reindex`).

### 5.2 Book Catalog web client — <http://localhost:8000/>

**In the browser:**

1. Open <http://localhost:8000/> and click **Connect** (leave the token empty unless you enabled `MCP_AUTH=apikey`). The log on the right shows the `initialize` request and response.
2. **Tools**: pick `search_books`, enter `sparql`, **Call**. The result lists *Learning SPARQL* (`b3`). Try `semantic web` too, and notice *Progressive Web Apps* among the results: keyword search matches the word "web".
3. **Resources**: read `catalog://books` (all 17 books), then fill the template `books://{book_id}` with `b9`.
4. **Prompts**: get `recommend_reading` with topic `rdf`. You get the text a host would send to the model.
5. Watch the **wire log**: every action is one JSON-RPC message (`tools/call`, `resources/read`, `prompts/get`…), with its response.

**From the command line** (health probe, no MCP involved):

```bash
curl http://localhost:8000/healthz
# {"status":"ok","auth":"none","read_only":false,"mcp_endpoint":"http://localhost:8000/mcp","rest_docs":"/api/docs"}
```

### 5.3 MCP Inspector — <http://localhost:6274>

**In the browser:**

1. Get the link with its access token: `docker compose logs inspector` (look for `http://…:6274?MCP_INSPECTOR_API_TOKEN=…`) and open it, with `localhost` as the host.
2. Choose **Streamable HTTP**. Use the URL `http://book-catalog:8000/mcp`: the Inspector runs inside Docker, so it uses service names, not `localhost`. Then **Connect**.
3. **Tools** → `search_books` → `query = rdf` → **Run Tool**. **Resources** → `books://b1`. **Prompts** → `recommend_reading`.
4. Open a second connection to `http://pgvector-search:8001/mcp`. Run `semantic_search` with `query = an app that keeps working without internet`, and check that each result has a `uri` like `books://b9`.
5. The **History / Notifications** panes show the raw requests and responses.

**Without the UI** (Inspector CLI mode, needs Node.js 22+ on your machine; uses `localhost` because it runs outside Docker):

```bash
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8000/mcp --transport http --method tools/list
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8001/mcp --transport http \
    --method tools/call --tool-name semantic_search --tool-arg query="SPARQL query language for RDF graphs" --tool-arg k=1
# {"content": [...], "structuredContent": {"result": [{"id": "b3", "uri": "books://b3", ...}]}, "isError": false}
```

```powershell
npx -y @modelcontextprotocol/inspector@latest --cli --server-url http://localhost:8000/mcp --transport http `
    --method resources/read --uri books://b9

npx -y @modelcontextprotocol/inspector@latest --cli --server-url http://localhost:8001/mcp --transport http `
    --method tools/call --tool-name semantic_search `
    --tool-arg "query=an app that keeps working without internet" --tool-arg k=3

```

### 5.4 Adminer — <http://localhost:8080>

1. Log in with **System** *PostgreSQL*, **Server** `db`, **Username** `rag`, **Password** `rag`, **Database** `rag`. (`db` is the Docker service name; Adminer runs inside Docker.)
2. Click the table **books** → **Select data**: 17 rows. `id` (b1…b17) is the catalog id, `embedding` shows 384 numbers, and `embedder` names the model that produced them.
3. Click **SQL command** and run the "books most similar to *Learning SPARQL*" query:

   ```sql
   SELECT id, title,
          round((1 - (embedding <=> (SELECT embedding FROM books WHERE id = 'b3')))::numeric, 3) AS similarity
   FROM books WHERE id <> 'b3'
   ORDER BY embedding <=> (SELECT embedding FROM books WHERE id = 'b3')
   LIMIT 3;
   ```

   You should get semantic-web books, such as *Semantic Web for the Working Ontologist* or *Linked Data*.
4. Still in **SQL command**: `SELECT id, title FROM books WHERE topics @> ARRAY['databases'];` → b2 and b15, using the GIN index on `topics`.
5. On the **books** table page, the **Indexes** list shows `books_embedding_hnsw` (HNSW) and `books_topics_gin`.

### 5.5 book-catalog MCP endpoint — `http://localhost:8000/mcp`

**With the scripted Python client** (hybrid setup, virtualenv active):

```bash
cd mcp-example
python client.py --url http://localhost:8000/mcp
# === Server ===  book-catalog v1.1.0 (protocol …)
# === Tools ===   search_books, catalog_stats, add_book
# === Call search_books('semantic web') ===  [b1] Linked Data …, …
```

**With raw JSON-RPC** (bash; shows the wire format, see [mcp-example §4.2](mcp-example/README.md#42-talking-raw-json-rpc-with-curl-to-see-the-wire-format)):

```bash
H='-H Content-Type:application/json -H Accept:application/json,text/event-stream'
SID=$(curl -s -D - -o /dev/null -X POST http://localhost:8000/mcp $H \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}' \
  | grep -i mcp-session-id | awk '{print $2}' | tr -d '\r')
curl -s -X POST http://localhost:8000/mcp $H -H "Mcp-Session-Id: $SID" -H "MCP-Protocol-Version: 2025-11-25" \
  -d '{"jsonrpc":"2.0","method":"notifications/initialized"}'
curl -s -X POST http://localhost:8000/mcp $H -H "Mcp-Session-Id: $SID" -H "MCP-Protocol-Version: 2025-11-25" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"catalog_stats","arguments":{}}}'
# event: message
# data: {"jsonrpc":"2.0","id":2,"result":{..."structuredContent":{"total_books":17,"oldest_year":1978,...}}}
```

**With the Inspector CLI** (any shell):

```bash
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8000/mcp --transport http --method resources/read --uri books://b3
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8000/mcp --transport http --method prompts/get --prompt-name recommend_reading --prompt-args topic=rdf
```

**From an AI host:** `claude mcp add --transport http book-catalog http://localhost:8000/mcp`, then ask Claude Code *"Which books about RDF are in the catalog, and from which years?"*. It should call `search_books` and cite b1, b3 and b7.

### 5.6 book-search MCP endpoint — `http://localhost:8001/mcp`

**Semantic search, and following a result back to the catalog** (Inspector CLI):

```bash
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8001/mcp --transport http \
    --method tools/call --tool-name semantic_search --tool-arg query="an app that keeps working without internet" --tool-arg k=3
# with OpenAI or the local model, the first result should be  "uri": "books://b9"  (Progressive Web Apps)

npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8000/mcp --transport http \
    --method resources/read --uri books://b9          # the same book, from the catalog server
```

**The linked write flow:** add a book on the catalog, re-index, find it by meaning. This **changes the catalog**; see the note in 5.8 on how to undo it.

```bash
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8000/mcp --transport http \
    --method tools/call --tool-name add_book --tool-arg title="Web Accessibility Cookbook" \
    --tool-arg author="Manuel Matuzović" --tool-arg year=2024 \
    --tool-arg description="Building pages that screen-reader and keyboard users can use."
# → "id": "b18"
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8001/mcp --transport http \
    --method tools/call --tool-name reindex
# → {"indexed_books": 18, "source": "MCP resource catalog://books at http://book-catalog:8000/mcp"}
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8001/mcp --transport http \
    --method tools/call --tool-name semantic_search --tool-arg query="screen reader users" --tool-arg k=1
# → "id": "b18"
```

Call `semantic_search` again *before* `reindex` and b18 is not found: the index only changes when it is re-built.

**From an AI host,** with both servers registered (`claude mcp add --transport http book-search http://localhost:8001/mcp`), ask: *"Add 'Web Accessibility Cookbook' by Manuel Matuzović (2024), about pages everyone can use, and then find books about screen readers."* The host should call `add_book`, then `reindex`, then `semantic_search`.

**With the agent** (needs the OpenAI key): `docker compose run --rm agent agent_langchain.py "Find me a book about publishing data that other sites can link to"`. It prints each `→ tool call` and `← result`.

### 5.7 PostgreSQL + pgvector — `localhost:5432`

**psql inside the container** (no local install needed; same command in PowerShell):

```bash
docker compose exec db psql -U rag -d rag -c "\dx vector"
#  vector | 0.8.2 | public | vector data type and ivfflat and hnsw access methods

docker compose exec db psql -U rag -d rag -c "SELECT count(*) AS books, min(embedder) AS embedder FROM books;"
#  17 | openai/text-embedding-3-small

docker compose exec db psql -U rag -d rag -c "SELECT id, title FROM books WHERE topics @> ARRAY['databases'];"
#  b15 | PostgreSQL: Up and Running
#  b2  | Designing Data-Intensive Applications
```

**From your machine** (published port; psql, DBeaver, pgAdmin, the VS Code PostgreSQL extension…): host `localhost`, port `5432`, database/user/password `rag`:

```bash
psql "postgresql://rag:rag@localhost:5432/rag" -c "SELECT id, title FROM books ORDER BY id LIMIT 3;"
```

**Prove the HNSW index is usable**, with the CLI service or locally:

```bash
docker compose run --rm cli search.py "anything" --explain
# Limit
#   ->  Index Scan using books_embedding_hnsw on books
#         Order By: (embedding <=> '[…query vector…]'::vector)
```

### 5.8 Everything at once: the smoke test

`pgvector-example/smoke_test.py` checks all of the above against the running services and prints ✔ or ✘ for each part. Its exit code is 0 only if everything passed, so it also works in CI.

```bash
docker compose up -d --build                         # the script is part of the image
docker compose run --rm cli smoke_test.py --docker   # Docker: uses the service names

cd pgvector-example && python smoke_test.py          # hybrid: uses localhost
```

```
1. Book Catalog MCP server  (http://book-catalog:8000/mcp)
  ✔ HTTP server is up  — /healthz and the web client answer
  ✔ tools, resources and prompt work  — book-catalog v1.1.0, …; 17 books; resource + prompt OK
  ✔ REST API (/api) and Swagger UI (/api/docs)  — 4 paths in the spec; /api/books/b3 → Learning SPARQL
2. Book-search MCP server  (http://pgvector-search:8001/mcp)
  ✔ semantic_search('SPARQL query language for RDF graphs') returns linked results  — Learning SPARQL (…) · …
  ✔ the result's uri resolves on the catalog server (the link)  — books://b3 resolves on the catalog: Learning SPARQL
  ✔ REST API (/api) and Swagger UI (/api/docs)  — GET /api/search → ['b3', …]; Swagger UI served
3. REST facade over MCP + search page  (http://rest-api:8002)
  ✔ GET /api/search → MCP → pgvector  — top hit: Learning SPARQL; empty query → 422; page served
4. PostgreSQL + pgvector  (db:5432/rag)
  ✔ index mirrors the catalog, one embedder, HNSW usable  — pgvector 0.8.2; 17 books embedded with 'openai/…'
8/8 checks passed
```

When a service is down, its checks show ✘ with the reason (e.g. `ConnectError`, or `HTTP 502` from the REST API), and the rest still run. The Inspector and Adminer are UIs, so test them by hand (5.3, 5.4).

`--write` adds the linked write flow from 5.6 (`add_book → reindex → semantic_search`). That **adds a test book to the catalog**. To undo it:

- **Docker:** `docker compose up -d --force-recreate book-catalog`. The catalog file lives inside the container, so this resets it. Then call `reindex`, or run `docker compose run --rm ingest`.
- **Hybrid:** restore `mcp-example/books.json` (`git checkout mcp-example/books.json`, or a copy) and run `python ingest.py`.

**Unit and integration tests** (no running services needed; they start their own): run `pytest -q` in `mcp-example`, `mcp-example/langchain-agent` and `pgvector-example`; see [section 3](#3-option-b-hybrid-database-in-docker-python-on-your-machine).

### 5.9 REST APIs and Swagger UI of both microservices

MCP describes itself to AI hosts (`tools/list`, `resources/list`), but it is not REST and has no OpenAPI document, so Swagger cannot show `/mcp`. That's why each server also has a REST interface on the **same port**, mounted at `/api`. It is generated by FastAPI from type-hinted functions, the same way the MCP SDK builds tool schemas.

| Microservice | Swagger UI | OpenAPI document | Code |
|---|---|---|---|
| book-catalog | <http://localhost:8000/api/docs> | `/api/openapi.json` | `mcp-example/catalog_rest.py`, mounted by `web.py` |
| book-search | <http://localhost:8001/api/docs> | `/api/openapi.json` | `pgvector-example/search_rest.py`, mounted by `mcp_search_server.py` |

Every REST operation has an MCP twin, and both call the same Python function:

| REST | MCP equivalent |
|---|---|
| `GET :8000/api/books` | resource `catalog://books` |
| `GET :8000/api/books/{id}` (404 if unknown) | resource `books://{id}` |
| `GET :8000/api/books/search?q=&max_results=` | tool `search_books` |
| `GET :8000/api/stats` | tool `catalog_stats` |
| `POST :8000/api/books` (201; 409 duplicate title; absent with `MCP_READ_ONLY`) | tool `add_book` |
| `GET :8001/api/search?q=&k=&topic=` (503 on embedder problems) | tool `semantic_search` |
| `POST :8001/api/reindex` | tool `reindex` |

**In the browser:** open <http://localhost:8000/api/docs>, expand `POST /books`, click **Try it out**, keep the example body and **Execute** (201, new id `b18`). Then in <http://localhost:8001/api/docs> run `POST /reindex` (`indexed_books: 18`, read through MCP) and `GET /search` with `q = publishing linked data with HTTP URIs`: the new book is among the results, with `uri: books://b18`. Finally `GET /books/{book_id}` with `b18` on :8000 follows that link. (This changes the catalog; undo it as described in [5.8](#58-everything-at-once-the-smoke-test).)

**From the command line**, the same flow:

```bash
curl -X POST http://localhost:8000/api/books -H "Content-Type: application/json" \
     -d '{"title":"Linked Data","author":"David Wood","year":2014,"topics":["linked data","rdf"],
          "description":"Publishing and interlinking structured data on the Web with RDF and HTTP URIs."}'
# {"id":"b18","title":"Linked Data",...}                    HTTP 201
curl -X POST http://localhost:8001/api/reindex
# {"indexed_books":18,"source":"MCP resource catalog://books at http://book-catalog:8000/mcp"}
curl "http://localhost:8001/api/search?q=publishing+linked+data+with+HTTP+URIs&k=2"
# {"query":"...","k":2,"topic":null,"results":[{"id":"b18","uri":"books://b18","title":"Linked Data",...},...]}
curl http://localhost:8000/api/books/b18
```

**Security:** the catalog's `/api` follows the `/mcp` settings. With `MCP_AUTH=apikey`, send `Authorization: Bearer <key>` or `X-API-Key: <key>`; in Swagger, click **Authorize** first. With `MCP_AUTH=oauth`, it needs a valid access token. The Swagger page and `openapi.json` stay readable without a key. Both services accept only the host names in their allow-list (`MCP_ALLOWED_HOSTS`, `MCP_PUBLIC_URL`), like `/mcp`; any other `Host` gets `400 Invalid host header`. book-search has no authentication, so keep port 8001 private.

**Why keep `rest_api.py` (:8002)?** It offers the same search over REST, but as a *separate* program that reaches book-search **through MCP**, as a client. The `/api` routes are the other design: **one service, two protocols**, sharing the code without an MCP round trip. Compare them in [6.2](#62-three-ways-to-consume-an-mcp-server).


---

## 6. Tools and approaches used in the examples

### 6.1 The building blocks

| Tool / technology | What it is | Why it's used here | Where |
|---|---|---|---|
| **MCP** (Model Context Protocol) | An open protocol, JSON-RPC 2.0, that lets AI applications discover and use external **tools**, **resources** and **prompts** in a uniform way | Both servers speak it. Any MCP host can use them without custom integration code | everywhere |
| **MCP Python SDK 2.3**: `MCPServer` | Declares tools, resources and prompts from type-hinted Python functions. Type hints and docstrings become JSON Schemas and descriptions | Writing both servers in a few lines; Pydantic return types give **structured output** | `server.py`, `mcp_search_server.py` |
| **MCP Python SDK 2.3**: `Client` | Connects to a server (stdio subprocess, HTTP URL, or in-memory object) and calls `list_tools`, `call_tool`, `read_resource`… | The scripted client, the REST API, the indexer (reading the catalog), the agent bridge and the tests | `client.py`, `rest_api.py`, `catalog.py`, `mcp_langchain.py` |
| **stdio transport** | The host launches the server as a subprocess and exchanges JSON-RPC over stdin/stdout | Local desktop hosts (Claude Desktop), tests, `MCP_TRANSPORT=stdio` in the agent | `python server.py` |
| **Streamable HTTP transport** | JSON-RPC over HTTP POST (answers as JSON or Server-Sent Events) with an `Mcp-Session-Id` | Remote and shared servers, Docker, the browser client and the REST API | `--transport http` |
| **MCP Inspector** | The official web UI for exploring any MCP server | Debugging: see the tools, call them, read the raw messages | `npx @modelcontextprotocol/inspector`, Docker |
| **Pydantic** | Data classes with type validation and JSON Schema generation | Tool outputs (`Book`, `BookHit`) become structured output with a schema; REST bodies are validated | `server.py`, `mcp_search_server.py`, `catalog_rest.py` |
| **Starlette / Uvicorn** | The ASGI web stack the SDK uses for HTTP | CORS, Host/Origin checks, API-key/OAuth auth around the catalog server | `web.py` |
| **PostgreSQL + pgvector** | A relational database plus a `vector` type, distance operators and ANN indexes (HNSW) | Vectors live next to ordinary columns (`topics`, `year`), with SQL filters and transactions | `db/init.sql`, `search.py` |
| **psycopg 3** + `pgvector` (Python) | The PostgreSQL driver, plus an adapter between NumPy arrays and the `vector` type | Inserting embeddings and running the similarity queries | `db.py`, `ingest.py`, `search.py` |
| **Adminer** | A one-file web UI for databases | Looking at the `books` table and its vectors without SQL tools | Docker, <http://localhost:8080> |
| **OpenAI Embeddings API** (`text-embedding-3-small`) | Hosted embedding models; the `dimensions` parameter shortens the vectors | The default embedder (`EMBEDDER=openai`): strong, multilingual embeddings with no local ML install, in a 384-d column | `embeddings.py` |
| **Sentence Transformers** (`all-MiniLM-L6-v2`) + **PyTorch** | A small open-weight model that turns text into 384-d embeddings; PyTorch runs it locally on the CPU | Optional (`EMBEDDER=sentence-transformers`): no key, and no data leaves your machine | `embeddings.py` |
| **FastAPI** + **OpenAPI / Swagger UI** | A Python web framework that validates requests and generates an OpenAPI document and Swagger UI from type hints | The REST interface of each microservice (`/api`, Swagger at `/api/docs`), and the REST facade over MCP | `catalog_rest.py`, `search_rest.py`, `rest_api.py` |
| **LangChain** (`create_agent`) | A framework to build LLM apps; `create_agent` is a ready-made tool-calling agent loop | Version 1 of the agent: MCP tools in, agent out | `agent_langchain.py` |
| **LangGraph** (`StateGraph`) | A library for agents as explicit graphs with state, checkpoints and interrupts | Version 2: memory, human approval before writes, MCP resource/prompt use | `agent_langgraph.py` |
| **OpenAI API** (`langchain-openai`) | The LLM that decides which tool to call | The agent's brain; same key as the embeddings | `mcp_config.py` |
| **pytest** | Python's test framework; fixtures provide temporary catalogs and in-memory servers | Offline tests: in-memory MCP sessions, `TestClient` for REST, the hashing embedder instead of OpenAI | `tests/` in each folder |
| **Docker Compose** | Declarative multi-container setups | One command for the whole stack; `include` merges both examples into one network | `docker-compose.yml` |

### 6.2 Three ways to consume an MCP server

The same `semantic_search` tool is used three ways in this repository. The difference is **who decides to call it**.

| Approach | Who decides | Needs an LLM? | Example | Use it when |
|---|---|---|---|---|
| **Scripted client** | your code, step by step | no | `client.py`, `catalog.py` (the indexer reads `catalog://books`) | automation, tests, server-to-server integration |
| **REST facade** | your endpoint, always the same tool | no | `rest_api.py` + `web/index.html` | ordinary web/mobile apps that need a stable, simple HTTP contract |
| **LLM host / agent** | the **model**, from tool descriptions | yes | Claude Desktop, Claude Code, VS Code, `langchain-agent/` | open-ended requests that may need several tools, in any order |

A fourth option skips MCP entirely: the servers' own **REST interface** (`/api`, [5.9](#59-rest-apis-and-swagger-ui-of-both-microservices)) calls the same Python functions as the MCP tools. Use it when a program only needs a fixed HTTP contract and you own the server; use `rest_api.py`'s pattern when the MCP server belongs to someone else.

The agent row is where MCP shines. The same two servers work unchanged in Claude, VS Code, ChatGPT and our LangChain agent. The agent uses `mcp_langchain.py`, a ~150-line bridge built on the SDK's `Client`, to turn MCP tools into LangChain tools. That makes visible what every host does internally: `tools/list` → function definitions for the LLM → `tools/call` when the model asks.

### 6.3 Two ways to search the same books

| | `search_books` (book-catalog) | `semantic_search` (book-search) |
|---|---|---|
| Technique | keyword matching: counts your words in the book's text | vector similarity: compares the *meaning* of the question and of each book |
| Example | "semantic web" also returns *Progressive Web Apps* (it contains "web") | "an app that keeps working without internet" finds *Progressive Web Apps* without sharing its key words |
| Strong at | exact names, titles, rare terms | paraphrases, synonyms, vague descriptions of a need |
| Cost | nothing | an embedding model + a vector index that must be kept in sync (`reindex`) |

### 6.4 How the two servers are linked

- **Same ids:** the Postgres primary key *is* the catalog id. Results carry `uri: books://{id}`, a resource of the catalog server (over REST: `GET :8000/api/books/{id}`).
- **The index reads the catalog over MCP:** with `CATALOG_MCP_URL` set, `ingest.py` and `reindex` read `catalog://books` as an MCP client of the catalog. Otherwise they read `mcp-example/books.json`.
- **Writes go to the owner:** `add_book` (`POST :8000/api/books`) only touches the catalog. `reindex` (`POST :8001/api/reindex`) syncs the index, deletions included. An agent with both servers chains *add_book → reindex → semantic_search*, and `pgvector-example/tests/test_linked_servers.py` checks it.

The diagram at the top of this README shows the same relationships. Full explanation: [pgvector-example/README.md §4](pgvector-example/README.md#4-how-this-example-is-linked-to-the-book-catalog).

### 6.5 Distance operators: what `<=>` means

pgvector adds **operators that measure how far apart two vectors are**. The search query in `search.py` uses one of them:

```sql
SELECT id, title, embedding <=> %(q)s AS distance   -- distance from each book to the question vector
FROM books
ORDER BY embedding <=> %(q)s                         -- nearest first
LIMIT %(k)s
```

**`<=>` is the cosine distance.** It compares the **direction** of two vectors and ignores their length:

`a <=> b  =  1 − cos(θ)`, where θ is the angle between `a` and `b`.

| Angle between the vectors | cos(θ) | `<=>` | For text embeddings it means |
|---|---|---|---|
| 0° (same direction) | 1 | **0** | same meaning |
| 90° (perpendicular) | 0 | **1** | unrelated |
| 180° (opposite) | −1 | **2** | opposite direction (rare with text) |

The `similarity` the tools and REST APIs return is `1 − distance` = cos(θ), so **higher is more similar**. A distance is the reverse: **lower is more similar**, which is why the query orders ascending.

**Why the direction?** An embedding model encodes *what a text is about* in the direction of its vector. Length carries little meaning (it tends to grow with the amount of text), so cosine is the usual choice for text. A toy example in two dimensions, run in PostgreSQL:

```sql
SELECT '[1,0]'::vector <=> '[0.8,0.6]';   -- 0.2   (36.9° apart: similar)
SELECT '[1,0]'::vector <=> '[8,6]';       -- 0.2   same direction, 10× longer: SAME cosine distance
SELECT '[1,0]'::vector <-> '[8,6]';       -- 9.22  Euclidean distance changes a lot with length
SELECT '[1,0]'::vector <=> '[0,1]';       -- 1     perpendicular: unrelated
```

**All the operators.** Each vector index is built for **one** operator, through its *operator class*. A query with a different operator ignores the index.

| Operator | Distance | Formula | Lower is closer? | HNSW operator class |
|---|---|---|---|---|
| `<=>` | **cosine** (used here) | 1 − cos(θ) | yes, range 0–2 | `vector_cosine_ops` |
| `<->` | Euclidean (L2) | √Σ(aᵢ − bᵢ)² | yes | `vector_l2_ops` |
| `<#>` | **negative** inner product | −Σ aᵢ·bᵢ | yes (multiply by −1 to get the inner product) | `vector_ip_ops` |
| `<+>` | taxicab (L1), pgvector ≥ 0.7 | Σ\|aᵢ − bᵢ\| | yes | `vector_l1_ops` |
| `<~>`, `<%>` | Hamming, Jaccard, on `bit` vectors | bits that differ / set overlap | yes | `bit_hamming_ops`, `bit_jaccard_ops` |

`<#>` returns the *negative* inner product because PostgreSQL index scans only work in ascending order: negating it makes "largest inner product" come first.

**Normalized vectors make the three main operators agree.** Our embedders return vectors of length 1 (see `embeddings.py`). For such vectors the inner product *is* the cosine, and the squared Euclidean distance is `2 − 2·cos(θ)`. So `<=>`, `<->` and `<#>` give the **same ranking**; only the numbers differ. pgvector recommends inner product for normalized vectors because it is the cheapest to compute. We keep `<=>` because its 0–2 scale is easier to read in class. Switching means changing *both* the query operator and the index's operator class.

**Don't confuse** `<=>` with SQL's own operators: `<>` means "not equal", and the `@>` in our topic filter means "array contains". Both are ordinary PostgreSQL. `<=>` exists only once the `vector` extension is installed.

### 6.6 Vector indexes: how HNSW finds the nearest books fast

**The problem.** A semantic search asks "which stored vectors are closest to the query vector?". The exact answer means computing the distance to **every row**, a sequential scan. That's instant for 17 books, but with millions of 384-number vectors every query becomes slow.

**The trade-off: approximate nearest neighbours (ANN).** A vector index gives up a little accuracy for a lot of speed. It returns *almost always* the true nearest neighbours, while looking at only a small fraction of the rows. **Recall** measures how good it is: the share of the true top-k that the index actually returns (e.g. 0.98).

**HNSW** (*Hierarchical Navigable Small World*, Malkov & Yashunin) is the ANN index used here (`books_embedding_hnsw` in `db/init.sql`). It has two ideas:

1. **A proximity graph.** Each vector is a node linked to a few of its nearest neighbours. To search, you start at some node and keep jumping to whichever neighbour is closer to the query. In a *small-world* graph a few hops are enough to cross the whole collection.
2. **Layers, like express and local trains.** Every vector is in the bottom layer; a random, ever smaller fraction is also in the layers above. Upper layers have few nodes and long links (express), lower layers have many nodes and short links (local).

```
 layer 2   A ─────────────────────── F                  few nodes, long jumps
           │                         │
 layer 1   A ──────── C ──────────── F ──── H
           │          │              │      │
 layer 0   A ── B ── C ── D ── E ── F ── G ── H ── I     every vector, short links
                                          ▲
                                        query
```

**Searching** (`ORDER BY embedding <=> query LIMIT k`):

1. Enter at the top layer and walk greedily towards the query (A → F).
2. Drop one layer and continue from there (F → H, then refine on layer 0).
3. On the bottom layer, keep a list of the best `ef_search` candidates found so far, exploring their neighbours until no candidate improves.
4. Return the best `k` of them, ordered by distance.

**Building.** Each new vector is given a random top layer, then linked to its `m` closest nodes on each layer it belongs to, found with the same search using `ef_construction` candidates. Nothing is trained, so, unlike IVFFlat, HNSW can be created on an **empty table** and stays correct as rows are inserted (as `ingest.py` and `reindex` do).

**The three knobs** (pgvector defaults, also used here):

| Setting | When | Default / here | Higher value means |
|---|---|---|---|
| `m` | `CREATE INDEX … WITH (m = 16)` | 16 | more links per node: better recall, more memory, slower build |
| `ef_construction` | `CREATE INDEX … WITH (ef_construction = 64)` | 64 | better-quality graph: better recall, slower build |
| `hnsw.ef_search` | per session/query: `SET hnsw.ef_search = 40` | 40 | more candidates per search: better recall, slower queries. Also caps how many rows one index scan can return |

**When PostgreSQL uses it.** All of these must hold:

- The query has the shape `ORDER BY embedding <=> $query LIMIT k` (ascending distance, with a `LIMIT`).
- The operator matches the index's **operator class**: `vector_cosine_ops` ↔ `<=>` (cosine), `vector_l2_ops` ↔ `<->` (Euclidean), `vector_ip_ops` ↔ `<#>` (inner product). Our index is cosine, so `<->` queries would ignore it. See [6.5](#65-distance-operators-what--means).
- The table is big enough for the index to be cheaper. With 17 rows the planner correctly prefers a sequential scan, which is why `search.py --explain` and section [5.7](#57-postgresql--pgvector--localhost5432) set `enable_seqscan = off` to *prove* the index is usable.
- The column has at most 2,000 dimensions (type `vector`); ours has 384.

**Filters need care.** pgvector applies the `WHERE` clause (e.g. our `topic` filter) *after* the index has returned its `ef_search` candidates. With a selective filter you can get **fewer than k results**: if 10% of the rows match, the default 40 candidates give about 4 matches. Since pgvector 0.8.0, `SET hnsw.iterative_scan = relaxed_order` makes the scan continue until enough rows pass the filter (capped by `hnsw.max_scan_tuples`, default 20,000). Other options are a higher `ef_search`, or a partial index per frequent filter value. (The GIN index on `topics` speeds up filter-only queries, but it can't be combined with the HNSW ordering.)

**HNSW or IVFFlat?** pgvector's other index, **IVFFlat**, groups the vectors into `lists` clusters (k-means) and searches only the `probes` nearest clusters. It builds faster and uses less memory, but it must be created **after** the data is loaded (the clusters are learned from it), and its recall drops as data changes until it is rebuilt. HNSW gives a better speed/recall balance and copes with inserts, so it's the usual default.

**Try it:** compare the exact and the approximate answer for the same query. Run it once with `SET enable_indexscan = off` (exact, sequential scan) and once with `SET enable_seqscan = off` (HNSW). With 17 books they'll match; on a large table, the overlap between the two top-k lists is the recall. More detail: [pgvector-example/README.md §3 and §6](pgvector-example/README.md#3-concepts-in-five-minutes) and the [pgvector documentation](https://github.com/pgvector/pgvector#hnsw).

---

## 7. Suggested learning path

| Step | Do this | What you learn |
|---|---|---|
| 1 | `mcp-example`: run `client.py`, then open the web client | MCP's three primitives (tools, resources, prompts) and its JSON-RPC messages |
| 2 | Open the same server in the **Inspector** | how a generic MCP client discovers and calls a server |
| 3 | Connect it to Claude Desktop, Claude Code or VS Code | how a real LLM host decides to call tools |
| 4 | `pgvector-example`: `ingest.py`, `search.py`, `--explain` | embeddings, cosine distance, HNSW indexes, SQL filters; keyword vs semantic search |
| 5 | Start `book-search` next to `book-catalog`; connect a host to both | two linked servers: follow `books://{id}`, add a book and `reindex` |
| 6 | Swagger UI of both servers (`/api/docs` on :8000 and :8001), then `pgvector-example/rest_api.py` + search page | one service with two protocols (MCP + REST/OpenAPI); then consuming an MCP server from ordinary code, no LLM needed |
| 7 | `mcp-example/langchain-agent` | the agent loop behind the hosts; the MCP → LangChain bridge; memory and human approval |
| 8 | *Advanced:* `mcp-example` §5 and §8 | putting servers on the internet (CORS, OAuth, tunnels) and the Docker MCP Toolkit |

---

## 8. Repository layout

```
.
├── .env.example                 # copy to .env: OPENAI_API_KEY (embeddings + LLM), models, EMBEDDER
├── certs/                       # optional: root certificates of a network that re-signs HTTPS (see its README)
├── requirements.txt             # ONE virtualenv for everything (combines the three lists below)
├── docker-compose.yml           # Option A: includes both examples' compose files + the agent
├── mcp-example/
│   ├── books.json               # THE catalog: 17 books, shared by both examples
│   ├── server.py, web.py        # book-catalog MCP server (stdio / Streamable HTTP + auth, CORS)
│   ├── catalog_rest.py          # its REST interface at /api (Swagger UI: /api/docs)
│   ├── client.py                # scripted MCP client
│   ├── webclient/index.html     # browser MCP client
│   ├── langchain-agent/         # OpenAI model + LangChain / LangGraph over both servers; mcp_langchain.py bridge
│   ├── client-configs/          # Claude Desktop, Claude Code, VS Code, Inspector configs
│   └── Dockerfile, docker-compose.yml
└── pgvector-example/
    ├── db/init.sql              # extension, books table, HNSW + GIN indexes
    ├── catalog.py               # reads the catalog via MCP (catalog://books) or from books.json
    ├── ingest.py, search.py     # embed + sync; semantic search CLI
    ├── mcp_search_server.py     # book-search MCP server: semantic_search, reindex
    ├── search_rest.py           # its REST interface at /api (Swagger UI: /api/docs)
    ├── rest_api.py, web/        # search page + REST endpoint that calls the MCP server
    ├── INSTALL-POSTGRES.md      # manual PostgreSQL + pgvector installation
    └── Dockerfile, docker-compose.yml
```

## 9. Common problems

| Symptom | Fix |
|---|---|
| `port is already allocated` (5432, 8000, 8001, 8002, 8080 or 6274) | Something else uses that port, often a local PostgreSQL on 5432. Stop it, or for Postgres use `POSTGRES_PORT=5433 docker compose up -d` and connect to 5433. |
| `relation "books" does not exist` | A database from an earlier version of these examples. Docker: `docker compose down -v`, then up again. Manual: apply `pgvector-example/db/init.sql`. |
| `ImportError: cannot import name 'RequestContext' from 'mcp.shared.context'` | An old `langchain-mcp-adapters` is installed next to MCP SDK 2.x. It's no longer used: `pip uninstall langchain-mcp-adapters`. |
| `client.py --url …` / the agent: `All connection attempts failed` | The server isn't running. Start it with `python server.py --transport http`. |
| `include` is not a valid key / unknown field | Your Docker Compose is older than v2.20. Update Docker Desktop, or start each example from its own folder. |
| The first `--build` takes very long with `EMBEDDER=sentence-transformers` | Expected: PyTorch (CPU) and the model are downloaded once. The default (`openai`) build is small. |
| Inspector asks for a token / "unauthorized" | Open the exact link from `docker compose logs inspector`. |
| Inspector can't connect to `localhost:8000` | Inside Docker, use service names: `http://book-catalog:8000/mcp`, `http://pgvector-search:8001/mcp`. |
| `Invalid host header` (HTTP 400) on `/api/...` | You reached the service by a name not in its allow-list. Add it to `MCP_ALLOWED_HOSTS` (Docker service names are already listed). |
| `401 Unauthorized` on the catalog's `/api/...` | The catalog runs with `MCP_AUTH=apikey`/`oauth`. Send the key or token, or click **Authorize** in Swagger UI. |
| Swagger UI page is blank | It loads its JavaScript and CSS from the jsDelivr CDN, so the browser needs internet access. `/api/openapi.json` works offline. |
| A newly added book isn't found by meaning | Call `reindex` on book-search, or run `python ingest.py`. |
| `EmbedderMismatchError: The index was built with '…'` | Indexing and search used different embedders (local, OpenAI or hashing). Set `EMBEDDER` to match, or re-run `ingest.py` / `reindex`. |
| `EMBEDDER=openai needs OPENAI_API_KEY` / agent: `Set OPENAI_API_KEY in the repository root .env` | `cp .env.example .env` at the repository root and set the key, or `export OPENAI_API_KEY=…`. In Docker, start from the root so Compose reads that `.env`. |
| `401 Unauthorized` from the catalog after copying `mcp-example/.env.example` | That template enables `MCP_AUTH=apikey`. Either delete `mcp-example/.env` (no auth on localhost), or put the same key in the root `.env` as `MCP_API_KEY` and `CATALOG_MCP_API_KEY` ([1.1](#11-configuration-copy-envexample-once-at-the-root)). |
| `cp: cannot stat '.env.example'` | You're not in the repository root, or the file was renamed. It must be `.env.example` next to `docker-compose.yml`. |
| `CERTIFICATE_VERIFY_FAILED … self-signed certificate in certificate chain` (in `docker compose logs ingest`) | Your network re-signs HTTPS (university/corporate proxy or antivirus). Put its root certificate in `certs/`; on Windows run `powershell -ExecutionPolicy Bypass -File certs\export-windows.ps1`. Then `docker compose up -d`. See [certs/README.md](certs/README.md). |
| `EMBEDDER=sentence-transformers needs the local model` | `pip install -r pgvector-example/requirements-local-model.txt` (install CPU-only PyTorch first), or go back to `EMBEDDER=openai`. |

Each example's README has a full troubleshooting table.
