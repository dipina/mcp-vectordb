# A ChatGPT agent over two MCP servers, with LangChain and LangGraph

This folder connects an **OpenAI ChatGPT model** (through the OpenAI API) to the two MCP servers of this repository. Both servers work on the same books:

| Server | Where | Tools | Also offers |
|---|---|---|---|
| `book-catalog` | `../server.py` (:8000) | `search_books` (keyword), `catalog_stats`, `add_book` | resource `catalog://books`, template `books://{id}`, prompt `recommend_reading` |
| `book-search` (optional) | `../../pgvector-example/mcp_search_server.py` (:8001) | `semantic_search` (by meaning, pgvector), `reindex` | results carry `books://{id}` links back to the catalog |

The **LLM decides by itself** which server and which tool to use. If the user describes a subject in their own words, it uses `semantic_search`. For an exact title or author, it uses `search_books`. After it adds a book, it calls `reindex` so the new book can be found by meaning.

| File | What it shows |
|---|---|
| `agent_langchain.py` | LangChain `create_agent`: the shortest path from MCP tools to an agent (about 10 lines that matter) |
| `agent_langgraph.py` | A hand-built LangGraph `StateGraph`: conversation memory, an MCP **resource** as context, an MCP **prompt** as a conversation starter, and **human approval** before writes, decided by the tools' MCP annotations |
| `mcp_langchain.py` | The **bridge** between MCP (SDK 2.3 `Client`) and LangChain: tools, resources and prompts. About 150 lines; read it to see what any MCP host does |
| `mcp_config.py` | Which servers to use (HTTP or stdio, API key/OAuth token) and which LLM, with clear error messages |
| `tests/test_offline.py` | End-to-end tests against the **real** servers with a scripted fake LLM, so no OpenAI key is needed |

```
 ChatGPT (OpenAI API)
        ▲  function calls / results
        │
 LangChain / LangGraph agent ── mcp_langchain.py ──► book-catalog  (Streamable HTTP or stdio)
                                                  └─► book-search   (Streamable HTTP or stdio)
```

## 1. How it works

### The bridge: MCP tools become LangChain tools

An LLM API like OpenAI's knows nothing about MCP. It only understands *function definitions*: a name, a description and a JSON Schema for the arguments. `mcp_langchain.py` translates between the two worlds:

1. **`tools/list`** on each server returns its tools with a name, description, JSON Schema and annotations. Each one becomes a LangChain `StructuredTool` whose `args_schema` **is** that JSON Schema. LangChain sends it to OpenAI as a function definition, unchanged.
2. When ChatGPT answers with a function call, LangChain runs the tool's coroutine. The bridge opens a session to the server that owns the tool and sends **`tools/call`**. The text of the result goes back to the model as a `ToolMessage`. If the tool fails, the model gets the error text and can try something else.
3. The MCP annotations (`readOnlyHint`, `idempotentHint`) are copied into `tool.metadata`, where the LangGraph version uses them to decide what needs approval.
4. **`resources/read`** and **`prompts/get`** are available as `read_resource()` and `get_prompt()`. The prompt comes back as LangChain chat messages.

Each operation opens a short MCP session (`initialize` → request → close). The tools therefore have no connection to keep alive, and an optional server that isn't running is simply skipped, with a warning.

Why not `langchain-mcp-adapters`? It is the official package for this. Its latest release (0.3.2, November 2026) still requires the old MCP SDK 1.x, so the agent would need a virtualenv separate from the servers. Our bridge needs only the current SDK, and shows that there is no magic involved.

### Version 1: `create_agent`

```python
tools = await mcp_client().get_tools()          # tools of book-catalog + book-search
agent = create_agent(ChatOpenAI(model="gpt-5.4-mini"), tools, system_prompt=SYSTEM_PROMPT)
await agent.ainvoke({"messages": [{"role": "user", "content": "Books about RDF?"}]})
```

`create_agent` (LangChain 1.x) builds a LangGraph graph under the hood. It runs the classic agent loop: the model calls tools, sees the results, and repeats until it answers. The script streams each step so you can watch the tool calls.

### Version 2: an explicit LangGraph graph

```
START → agent ──(tool calls?)──► approve ──► tools ──► agent …
           └──(no)──► END        (interrupts only before non-idempotent writes)
```

- **agent** node: `llm.bind_tools(tools)`, with a system prompt that includes the MCP resource `catalog://books`.
- **approve** node: tools that are read-only or idempotent run directly. Here that means `search_books`, `catalog_stats`, `semantic_search` and `reindex`. For `add_book`, LangGraph's `interrupt()` pauses the graph and asks `Approve? [y/N]`. If you say no, the model receives a rejection message and carries on.
- **tools** node: the prebuilt `ToolNode` executes the MCP calls.
- `InMemorySaver` checkpointer: the conversation is kept per `thread_id`, so follow-up questions work and the graph can pause and resume.
- `--prompt TOPIC` starts the chat from the catalog's **MCP prompt** `recommend_reading`.

## 2. Setup

Use the repository's single virtualenv; see the [top-level README](../../README.md#3-option-b-hybrid-database-in-docker-python-on-your-machine). Then:

The OpenAI key lives in the **repository root `.env`**, shared with the semantic search, which uses it for embeddings:

```bash
cp .env.example .env        # at the repository root: set OPENAI_API_KEY (and OPENAI_MODEL if you like)
```

`mcp_config.py` reads the root `.env`. `langchain-agent/.env` is optional, for agent-only overrides such as a different model or the MCP URLs; values there win over the root file. Get a key at <https://platform.openai.com/api-keys>. It is **API** billing, separate from a ChatGPT Plus/Pro subscription. `gpt-5.4-mini` is a cheap default with good tool calling; any tool-calling OpenAI model works through `OPENAI_MODEL`.

Start the servers in other terminals (same virtualenv):

```bash
cd mcp-example && python server.py --transport http                   # book-catalog on :8000
cd pgvector-example && python mcp_search_server.py --transport http   # book-search on :8001 (optional;
                                                                      # needs the database, see its README)
```

If the catalog runs with `MCP_AUTH=apikey`, put the same key in the agent's `.env` as `MCP_API_KEY`. With the default settings it needs no key on localhost.

## 3. Run

```bash
python agent_langchain.py "I want to learn how to publish data that other websites can link to"
#   → tool call: semantic_search({'query': 'publishing linked data on the web'})
#   ← semantic_search: {"id": "b1", "uri": "books://b1", "title": "Linked Data: Evolving the Web …
#   Start with [b1] Linked Data: Evolving the Web into a Global Data Space (2011) …

python agent_langgraph.py --prompt "semantic web"
you> add "Web Accessibility Cookbook" by Manuel Matuzović, 2024, about accessible HTML
⚠️  Allow these write operations?
   add_book({'title': 'Web Accessibility Cookbook', 'author': 'Manuel Matuzović', 'year': 2024, …})
   Approve? [y/N] y
Added as [b18] and re-indexed, so it can now be found by meaning …
```

The tool calls and final wording come from the model, so they vary from run to run.

### Transports and authentication (`.env`)

| Setting | Effect |
|---|---|
| `MCP_TRANSPORT=http` (default), `MCP_URL=…` | Streamable HTTP to the catalog, local or remote (e.g. a tunnel URL) |
| `SEARCH_MCP_URL=http://localhost:8001/mcp` (default) | The semantic-search server. Set it empty to use the catalog alone |
| `MCP_API_KEY=…` / `MCP_BEARER_TOKEN=…` | Sends `Authorization: Bearer …` to the catalog (`MCP_AUTH=apikey` / `oauth` on the server) |
| `MCP_TRANSPORT=stdio` | The bridge launches both servers as subprocesses with **this same Python**: no network, no auth, and no other terminals needed |

Gotcha with stdio: the MCP stdio client starts each server with a **minimal environment** (PATH, HOME…), not yours. `mcp_config.py` forwards `BOOKS_FILE` and `MCP_READ_ONLY` to the catalog. To the search server it forwards `DATABASE_URL`, `EMBEDDER`, `BOOKS_FILE` and `HF_HOME`, plus `OPENAI_API_KEY` and `OPENAI_EMBEDDING_MODEL`, which it needs for embeddings. Add any other variable your servers need to those lists.

Adding a third server is one more entry in `connections()`.

### Or run it in Docker

From the **repository root**, with the whole stack running (`docker compose up -d --build`):

```bash
# OPENAI_API_KEY comes from the root .env (or your shell)
docker compose run --rm agent agent_langchain.py "Which books about RDF do you have?"
docker compose run --rm agent agent_langgraph.py --prompt "semantic web"   # interactive chat
```

The `agent` service reaches `book-catalog:8000` and `pgvector-search:8001` by service name. If you enabled `MCP_AUTH=apikey` in `mcp-example/.env`, also export `MCP_API_KEY` with the same key.

## 4. Tests (no OpenAI key needed)

```bash
pytest -q        # 4 passed (the two-server test is skipped if the pgvector database isn't reachable)
```

`ScriptedChatModel` replays prepared `AIMessage`s, including tool calls. The tests still start the **real** MCP servers over stdio and run the real LangChain and LangGraph code. They check that:

- a tool result really comes back from MCP;
- the bridge carries the JSON Schemas, the annotations and the prompts over correctly;
- only `add_book` triggers the approval interrupt; rejecting it leaves the catalog untouched, and approving it writes the book;
- the MCP resource is injected into the system prompt;
- with both servers: `reindex` and then `semantic_search` return a result linked to `books://b3`.

## 5. Troubleshooting

| Message | Meaning / fix |
|---|---|
| `Set OPENAI_API_KEY in the repository root .env` | At the repository root, `cp .env.example .env` and put your key there, or export it in your shell |
| `[mcp] 'book-search' not reachable` | The semantic-search server isn't running. The agent continues with the catalog's tools only |
| `MCP server answered 401 Unauthorized` | `MCP_API_KEY` doesn't match `MCP_API_KEYS` on the server, or an OAuth token is missing or expired |
| `MCP server answered 421/403` | The server's Host/Origin guard rejected the hostname (tunnel or proxy). Set `MCP_PUBLIC_URL` or `MCP_ALLOWED_HOSTS` on the server |
| `Cannot reach http://…/mcp` | The catalog isn't running, or the URL/port is wrong |
| `ImportError: cannot import name 'RequestContext' from 'mcp.shared.context'` | An old `langchain-mcp-adapters` is installed alongside MCP SDK 2.x. It isn't used any more: `pip uninstall langchain-mcp-adapters` |
| `openai.APIConnectionError` with `CERTIFICATE_VERIFY_FAILED` (Docker) | Your network re-signs HTTPS: put its root certificate in the repository's `certs/` folder ([certs/README.md](../../certs/README.md)) |
| `openai.AuthenticationError` | `OPENAI_API_KEY` is invalid (it must be an API key, not a ChatGPT login) |
| The model never calls tools | Use a tool-calling model, and keep the servers' tool descriptions and docstrings precise: they are what ChatGPT reads |

## 6. Exercises

1. Replace the hand-written approve node in version 1 with LangChain's `HumanInTheLoopMiddleware`.
2. Make the agent answer "which books are similar to b3?". Hint: read `books://b3` from the catalog, then pass its description to `semantic_search`.
3. Swap `ChatOpenAI` for `ChatAnthropic` or a local model (`ChatOllama`): the MCP side doesn't change at all. That's the point of the protocol.
4. Serve the graph with `langgraph dev` (LangGraph Studio) and watch the interrupts in the UI.

References: [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) · [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents) · [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) · [OpenAI models](https://developers.openai.com/api/docs/models)
