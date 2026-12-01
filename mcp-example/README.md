# MCP example: a Book Catalog server

This is a small, self-contained **Model Context Protocol (MCP)** server and client in Python. It shows all three server primitives (tools, resources and prompts), both transports (stdio and Streamable HTTP), and every common way to inspect and connect to an MCP server:

- in the **browser**, with the MCP Inspector, or with the bundled **web client** (a plain web page talking MCP with `fetch`);
- from **websites, remote clients and ChatGPT**, with the access problems solved: CORS, Host/Origin checks, API-key or OAuth authentication, and public HTTPS (section 5);
- from **AI hosts** such as Claude Desktop, Claude Code and VS Code;
- from a **ChatGPT model driven by LangChain/LangGraph** (`langchain-agent/`, section 7), together with the semantic-search server of `../pgvector-example`;
- through **Docker Desktop**: the MCP Toolkit, its Gateway and the MCP Catalog.

**Linked with `../pgvector-example`.** Both examples work on the same 17 books in `books.json`. This server *owns* them: keyword search, statistics, `add_book`, and the resources `catalog://books` and `books://{id}`. The pgvector example indexes the same books as embeddings and serves search **by meaning** through a second MCP server, `book-search`. It reads the catalog through this server's `catalog://books` resource, and its results point back here as `books://{id}`. See the [top-level README](../README.md) for the full picture.

The Python code, tests, stdio/HTTP transports and Inspector commands were tested with the official MCP Python SDK **2.3.0** and MCP Inspector **2.14.0** (November 2026). The Docker commands follow Docker's current documentation.

> **Start here (5 minutes).** You don't need to read everything below.
>
> 1. **With Python:** run the four commands in [section 3](#3-quick-start). `client.py` shows the whole protocol in one script.
> 2. **With Docker only:** `docker compose up --build`, then open <http://localhost:8000/> (web client) and <http://localhost:6274> (Inspector, link in `docker compose logs inspector`). From the repository root, `docker compose up -d --build` starts this server *and* the pgvector example together.
> 3. Click through tools, resources and prompts in the web client or the Inspector ([section 6](#6-browsing-mcp-servers-in-the-browser)).
> 4. Connect a real host: Claude Desktop, Claude Code or VS Code ([section 7](#7-connecting-the-server-to-ai-hosts-and-agents)).
>
> Sections 5 (exposing the server publicly, CORS, OAuth) and 8 (Docker MCP Toolkit) are **advanced**: come back to them when you need to put a server on the internet or share it with a team.

| Section | Level | You'll learn |
|---|---|---|
| 1. What MCP is | basics | hosts, clients, servers; tools vs resources vs prompts; stdio vs HTTP |
| 2–3. Files, quick start | basics | how the Python code maps to the protocol |
| 4. Running over HTTP | basics | the web client; raw JSON-RPC with curl |
| 5. Exposing the server | advanced | Host/Origin checks, CORS, API keys, OAuth, tunnels, ChatGPT |
| 6. Inspector | basics | debugging any MCP server in the browser |
| 7. AI hosts and agents | basics | Claude Desktop, Claude Code, VS Code, LangChain/LangGraph |
| 8. Docker MCP Toolkit | advanced | catalog, profiles, gateway; packaging this server |

---

## 1. What MCP is, in one page

MCP is an open protocol that standardises how an AI application gets context and actions from outside systems. It uses **JSON-RPC 2.0** messages.

```
┌──────────────────────────┐        JSON-RPC         ┌─────────────────────────┐
│ Host (Claude Desktop,    │  ◄──────────────────►   │ MCP server              │
│ VS Code, an agent…)      │   stdio  or  HTTP       │ (this repo: server.py)  │
│   └─ MCP client          │                         │  tools / resources /    │
└──────────────────────────┘                         │  prompts                │
                                                     └─────────────────────────┘
```

| Primitive | Who controls it | Meaning | In this example |
|---|---|---|---|
| **Tool** | the model | A function the LLM may decide to call, with a JSON-Schema input (and optionally a typed output) | `search_books`, `add_book`, `catalog_stats` |
| **Resource** | the application | Read-only data addressed by a URI. The host chooses what to load into context | `catalog://books`, template `books://{book_id}` |
| **Prompt** | the user | A parameterised prompt template, usually exposed as a slash command | `recommend_reading(topic, level)` |

There are two **transports**:

- **stdio**: the host launches the server as a child process and exchanges messages over stdin/stdout. Desktop hosts use this by default. Never `print()` to stdout in a stdio server, because stdout *is* the protocol channel.
- **Streamable HTTP**: the server listens on one endpoint (here `http://localhost:8000/mcp`) and answers JSON-RPC POSTs, optionally streaming results as Server-Sent Events. This is how remote MCP servers are deployed. It replaced the older HTTP+SSE transport.

Protocol versions are dates. The SDK used here speaks the **2026-07-28** revision, in which HTTP requests are stateless and self-describing. It still serves older clients that use the **2025-11-25** `initialize` handshake, as section 4.2 shows.

---

## 2. Files

```
mcp-example/
├── server.py                 # The MCP server: tools/resources/prompt + build_server() factory
├── web.py                    # HTTP exposure: auth (none/apikey/oauth), CORS, Host/Origin checks
├── catalog_rest.py           # REST interface at /api (same functions as the MCP tools); Swagger UI at /api/docs
├── webclient/index.html      # Browser MCP client served at http://localhost:8000/
├── client.py                 # A scripted MCP client: discovers and calls everything (--api-key)
├── books.json                # The 17 books (id, title, author, year, topics, description); shared with ../pgvector-example
├── .env.example              # All HTTP/auth settings, documented
├── requirements.txt          # mcp>=2.3,<3, fastapi (REST at /api), pyjwt (OAuth mode)
├── requirements-dev.txt      # + pytest, anyio, httpx
├── tests/test_server.py      # In-memory protocol tests
├── tests/test_web.py         # Auth modes, CORS preflight, Host/Origin checks, OAuth JWTs
├── tests/test_rest.py        # REST interface: endpoints, Swagger/OpenAPI, auth, host check
├── pytest.ini                # limits `pytest` to tests/ (run the agent's tests from langchain-agent/)
├── langchain-agent/          # ChatGPT (OpenAI API) + LangChain / LangGraph calling this server and book-search
├── Dockerfile                # Container image; default CMD = stdio
├── docker-compose.yml        # Server over HTTP + Inspector (+ optional public tunnel)
├── docker-mcp-server.yaml    # Server definition for the Docker MCP Toolkit
└── client-configs/
    ├── claude_desktop_config.json
    ├── claude-code.mcp.json  # rename to .mcp.json in a project for Claude Code
    ├── vscode.mcp.json       # copy to .vscode/mcp.json
    └── inspector.config.json # for the Inspector's --config option
```

---

## 3. Quick start

Requires Python 3.10+ (tested on 3.13). Node.js 22+ is needed only for the Inspector. The whole repository uses **one virtualenv**, created at its root. If you only want this example, `pip install -r mcp-example/requirements-dev.txt` is enough.

```bash
python -m venv .venv                         # at the repository root
source .venv/bin/activate                    # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd mcp-example
python client.py                     # spawns server.py over stdio and exercises it
pytest -q                            # 18 passed (protocol, HTTP security layer, REST interface)
```

Expected output (abridged):

```
=== Server ======================================================
book-catalog v1.1.0  (protocol 2026-07-28)
=== Tools =======================================================
- search_books: Keyword search: books whose title, author, topics or description contain the words.
- catalog_stats: Summarise the catalog: size, year range and most frequent topics.
- add_book: Add a new book to the catalog.
=== Call search_books('semantic web') ===========================
- [b1] Linked Data: Evolving the Web into a Global Data Space (2011)
- [b9] Progressive Web Apps (2018)
- [b7] Semantic Web for the Working Ontologist (2020)
...
```

Notice *Progressive Web Apps* in second place: `search_books` just counts the words you typed, and "web" appears in that book's text. This is the limit of keyword search that the pgvector example's `semantic_search` addresses.

### How the server code maps to the protocol

```python
from mcp.server import MCPServer          # SDK v2 name (was FastMCP in v1)

def search_books(query: str, max_results: int = 5) -> list[Book]: ...
#   type hints   -> inputSchema (JSON Schema) the model sees
#   docstring    -> tool description
#   return type  -> outputSchema + structuredContent (Book is a Pydantic model)

def build_server(read_only=False, token_verifier=None, auth=None) -> MCPServer:
    server = MCPServer(name="book-catalog", version="1.0.0", instructions="…",
                       token_verifier=token_verifier, auth=auth)
    server.tool(title="Search books", annotations=READ_ONLY)(search_books)
    if not read_only:
        server.tool(title="Add a book", annotations=WRITES)(add_book)
    server.resource("books://{book_id}", mime_type="application/json")(book_by_id)  # {..} = template
    server.prompt(title="Recommend reading")(recommend_reading)
    return server
```

Most tutorials use decorators on a global object (`@mcp.tool()`). That's the same API applied directly. Here a **factory** registers the functions instead, so the same tools can be served openly over stdio, read-only for a public demo, or behind OAuth. `ToolAnnotations(read_only_hint=…)` tells hosts which tools are safe to run without asking: ChatGPT, Claude and the LangGraph agent all use it.

Raising an exception inside a tool does not crash the server: the SDK returns a tool result with `isError: true`. **Which exception you raise matters**, though:

- `ToolError` (from `mcp.server.mcpserver.exceptions`) means "a failure I expected". Its message reaches the client, so the model can read it and recover. `add_book` raises it for duplicates: *"'Learning SPARQL' is already in the catalog"*.
- Any other exception is treated as a crash. The client only sees *"Error executing tool add_book"*, and the traceback stays in the server log, so internal details never leak.
- For resources, the equivalents are `ResourceError` and `ResourceNotFoundError`: `books://b99` answers *"No book with id 'b99'"*.

> **Note on SDK versions:** in `mcp` 1.x the class was `from mcp.server.fastmcp import FastMCP`. Version 2 renamed it to `MCPServer` and changed some client APIs. Pin `mcp<2` if you must run old tutorial code.

---

## 4. Running over HTTP

```bash
python server.py --transport http                 # MCP: http://localhost:8000/mcp
                                                  # REST + Swagger UI: http://localhost:8000/api/docs
                                                  # web client: http://localhost:8000/
python client.py --url http://localhost:8000/mcp  # same demo, over HTTP
```

With no `.env` the server is open (`MCP_AUTH=none`) and only reachable from your own machine. That's the right default for development. Section 5 explains how to open it up safely.

**Two interfaces, one port.** Over HTTP the server also has a REST interface at `/api` (`catalog_rest.py`), described by OpenAPI, with **Swagger UI at <http://localhost:8000/api/docs>**. It calls the same Python functions as the MCP primitives:

| REST | MCP |
|---|---|
| `GET /api/books` | resource `catalog://books` |
| `GET /api/books/{id}` | resource `books://{id}` |
| `GET /api/books/search?q=` | tool `search_books` |
| `GET /api/stats` | tool `catalog_stats` |
| `POST /api/books` (not with `MCP_READ_ONLY`) | tool `add_book` |

Swagger can't show `/mcp` itself: MCP is JSON-RPC on a single URL and describes itself with `tools/list`, not with OpenAPI. `/api` uses the same security settings as `/mcp` (API key or OAuth token; click **Authorize** in Swagger), and accepts the same host names. Over stdio there is no HTTP, so no `/api`.

### 4.1 Using the bundled web client

Open <http://localhost:8000/>. The page (`webclient/index.html`, no build step and no SDK) runs the MCP handshake with `fetch`, then builds forms from each tool's JSON Schema, reads resources and renders prompts. Its **wire log** shows every JSON-RPC message, which makes it a good classroom view of the protocol. If the server requires a key, choose *Bearer token* and paste it. The key stays in the page's memory only.

### 4.2 Talking raw JSON-RPC with curl (to see the wire format)

This uses the 2025-11-25 handshake, which is easy to follow by hand:

```bash
H='-H Content-Type:application/json -H Accept:application/json,text/event-stream'

# 1) initialize -> the response header carries the session id
SID=$(curl -s -D - -o /dev/null -X POST http://127.0.0.1:8000/mcp $H \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}' \
  | grep -i mcp-session-id | awk '{print $2}' | tr -d '\r')

# 2) confirm initialisation (a notification: no id, HTTP 202)
curl -s -X POST http://127.0.0.1:8000/mcp $H -H "Mcp-Session-Id: $SID" \
  -H "MCP-Protocol-Version: 2025-11-25" -d '{"jsonrpc":"2.0","method":"notifications/initialized"}'

# 3) call a tool
curl -s -X POST http://127.0.0.1:8000/mcp $H -H "Mcp-Session-Id: $SID" \
  -H "MCP-Protocol-Version: 2025-11-25" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"search_books","arguments":{"query":"sparql"}}}'
```

The answer arrives as an SSE frame (`event: message` / `data: {...}`) containing `content` (text for the model) and `structuredContent` (typed JSON). Other methods to try: `tools/list`, `resources/list`, `resources/templates/list`, `resources/read` (with `{"uri":"books://b1"}`), `prompts/list` and `prompts/get`.

---

## 5. Exposing the server: websites, remote clients and ChatGPT

Once anything other than a local process talks to the server, four *independent* gates can block it. Each fails with its own symptom, so look at the symptom first:

| Gate | Who enforces it | Symptom | Fix (`.env`) |
|---|---|---|---|
| **1. Host/Origin check** (anti DNS-rebinding) | the MCP SDK, on the server | `421 Invalid Host header` behind a tunnel or proxy; `403 Invalid Origin` from another website | `MCP_PUBLIC_URL`, `MCP_ALLOWED_HOSTS`, `MCP_CORS_ORIGINS` |
| **2. CORS** | the *browser* | Console: "blocked by CORS policy"; `fetch` throws "Failed to fetch" | `MCP_CORS_ORIGINS=https://your-site` |
| **3. Authentication** | `web.py` / the SDK | `401 Unauthorized` with `WWW-Authenticate: Bearer …` | `MCP_AUTH` + `MCP_API_KEYS` or `OAUTH_*` |
| **4. Reachability** | the network | ChatGPT: "couldn't connect"; timeouts | public **HTTPS** URL (tunnel or deployment) |

`web.py` puts these together in the right order. Outermost first: **CORS** (so browser preflight `OPTIONS` requests are answered before auth can reject them) → **API key** → **OAuth bearer check** → **Host/Origin check** → MCP handler. It also serves `/healthz`, which is unauthenticated for probes, and the web client on `/`.

### 5.1 Choose an authentication mode

| `MCP_AUTH` | Works with | Use it for |
|---|---|---|
| `none` | everything | localhost; a **read-only** public demo (`MCP_READ_ONLY=true` removes `add_book`) |
| `apikey` | web client, LangChain/LangGraph, `client.py`, Inspector, Claude Code, VS Code, curl. **Not** ChatGPT's connector UI | your own apps and classes: simple and effective |
| `oauth` | everything above **plus** ChatGPT and Claude.ai remote connectors | real users, logging in through an identity provider |

ChatGPT accepts only **OAuth, No Authentication, or "Mixed"** (unauthenticated initialize/list, per-tool OAuth). There is nowhere to paste an API key, so for ChatGPT the choice is `MCP_AUTH=oauth`, or `none` combined with `MCP_READ_ONLY=true`.

Never put a secret in the URL (`…/mcp?key=…`). URLs end up in logs, browser history and Referer headers, so this server deliberately refuses that pattern.

### 5.2 API keys (your own website, agents, Inspector)

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"     # make a key
# .env
MCP_AUTH=apikey
MCP_API_KEYS=<that key>[,<another for a second client>]
```

Clients send `Authorization: Bearer <key>` (`X-API-Key: <key>` also works):

```bash
python client.py --url http://localhost:8000/mcp --api-key <key>
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8000/mcp --transport http \
    --header "Authorization: Bearer <key>" --method tools/list
claude mcp add --transport http book-catalog-http http://localhost:8000/mcp --header "Authorization: Bearer <key>"
```

In the Inspector web UI, put the token in **Authentication → Bearer token**. Without a key, every MCP SDK client shows a clear message: the server returns its 401 as a JSON-RPC error that says what to send.

> A key embedded in a **public** web page is not a secret: anyone can read it in DevTools. For a page used by other people, either keep the key server-side (your site's backend calls the MCP server), or use OAuth so each user logs in.

### 5.3 Calling the server from another website (CORS)

The bundled page is **same-origin** (`http://localhost:8000/` → `/mcp`), so it needs no CORS. A page served from somewhere else, e.g. your course site or a Vite dev server on `:5173`, is **cross-origin**:

```bash
MCP_CORS_ORIGINS=http://localhost:5173,https://my-course-site.example.org
```

This one setting does two things:

- it adds the CORS headers. That includes `Access-Control-Expose-Headers: Mcp-Session-Id`, without which a browser client can't read its session id;
- it adds those origins to the Host/Origin allow-list.

To try it, serve the client from a second origin and point it at the server:

```bash
cd webclient && python -m http.server 5500
# open http://localhost:5500/index.html?server=http://localhost:8000/mcp
```

With `MCP_CORS_ORIGINS=http://localhost:5500` it connects. Without it the page shows "Network/CORS error" and names the origin to add. Both cases were verified in headless Chrome.

### 5.4 Public HTTPS: tunnels and ChatGPT

ChatGPT runs in OpenAI's cloud, so it can't reach `localhost`. Give the server a public HTTPS URL:

```bash
# Option A: Cloudflare quick tunnel (free, no account; random URL each run)
cloudflared tunnel --url http://localhost:8000
# Option B: ngrok (free static domain with an account)
ngrok http 8000
# Option C: Docker
MCP_ALLOWED_HOSTS='*' docker compose --profile public up --build
docker compose logs tunnel | grep trycloudflare.com
```

Then tell the server its public name, so the Host check accepts it and OAuth metadata is correct:

```bash
MCP_PUBLIC_URL=https://<random-words>.trycloudflare.com      # no trailing /mcp
```

Without this, requests through the tunnel fail with **421 Invalid Host header**. That's the most common "it works locally but not remotely" problem.

**Adding it to ChatGPT** (the menu names have moved several times during 2026):

1. Enable developer mode for apps/connectors in ChatGPT settings. Look under *Apps & Connectors → Advanced*, or the newer *Plugins → + → Add custom MCP server*.
2. Server URL: `https://<your-public-host>/mcp`.
3. Authentication: *No authentication* (only with `MCP_READ_ONLY=true`) or *OAuth* (section 5.5).
4. ChatGPT lists the tools. Read-only tools (thanks to `readOnlyHint`) run directly; `add_book` asks for confirmation.

Developer mode is a paid-plan feature, and some plans only allow read-only connectors. Check your plan if write tools don't appear.

### 5.5 OAuth (ChatGPT, Claude.ai, real users)

In OAuth mode the server is an **OAuth 2.1 resource server**. It never sees passwords. An external **identity provider** (Auth0, Keycloak, Microsoft Entra ID, Okta, AWS Cognito…) logs users in and issues JWT access tokens, and `web.py` checks their signature (JWKS), issuer, audience, expiry and scopes. The flow:

```
ChatGPT ──POST /mcp──► 401 + WWW-Authenticate: Bearer resource_metadata=".../.well-known/oauth-protected-resource/mcp"
ChatGPT ──GET metadata──► {"resource": ".../mcp", "authorization_servers": ["https://your-idp/"]}
ChatGPT ──► identity provider: user logs in, consents ──► access token (aud = .../mcp)
ChatGPT ──POST /mcp + Authorization: Bearer <JWT>──► 200
```

Configuration:

```bash
MCP_AUTH=oauth
MCP_PUBLIC_URL=https://books.example.org               # stable URL: OAuth breaks if it changes
OAUTH_ISSUER=https://your-tenant.eu.auth0.com/         # must match the token's "iss" exactly
OAUTH_AUDIENCE=https://books.example.org/mcp           # default: MCP_PUBLIC_URL + /mcp
OAUTH_REQUIRED_SCOPES=books:read                       # optional
```

On the identity-provider side:

1. Create an **API / resource** whose identifier (audience) is `https://books.example.org/mcp`, and define the scopes.
2. Create a **client** for ChatGPT with redirect URI `https://chatgpt.com/connector_platform_oauth_redirect`. Paste its client id/secret into ChatGPT's OAuth settings, or enable Dynamic Client Registration if your provider supports it.
3. Issue **JWT** access tokens. Opaque tokens would need introspection instead of `JWTTokenVerifier`.
4. Because tunnels' random URLs change every run, use a named tunnel, an ngrok static domain or a real deployment for OAuth.

`tests/test_web.py` checks this mode with a locally generated RSA key. It tests the metadata endpoint, the `WWW-Authenticate` header, a valid token, and rejection of tokens with the wrong audience, an expiry in the past or missing scopes.

### 5.6 Behind your own reverse proxy (nginx, Traefik, Caddy)

- Proxy `/mcp` with response **buffering off** (SSE streams). In nginx use `proxy_buffering off; proxy_read_timeout 1h;`.
- Forward `Host` (or set `MCP_PUBLIC_URL`) and `X-Forwarded-Proto`. `uvicorn` trusts forwarded headers from `FORWARDED_ALLOW_IPS`.
- Terminate TLS at the proxy. Keep the app on `127.0.0.1` or a private Docker network.

---

## 6. Browsing MCP servers in the browser

### 6.1 MCP Inspector, the official web UI (recommended)

The Inspector is the protocol's own debugging tool. It is a web app that acts as an MCP client, so you can click through tools, resources and prompts and watch every JSON-RPC message.

```bash
# Option A: let the Inspector launch the server over stdio
npx @modelcontextprotocol/inspector python server.py

# Option B: start the HTTP server first, then open the Inspector and connect to the URL
python server.py --transport http
npx @modelcontextprotocol/inspector
```

The console prints a link such as `http://127.0.0.1:6274?MCP_INSPECTOR_API_TOKEN=…`. Open that exact link, because the token protects the Inspector, which can launch local processes. Then, in the UI:

1. Pick the transport: **STDIO** (command `python`, args `server.py`) or **Streamable HTTP** (URL `http://localhost:8000/mcp`). If the server uses `MCP_AUTH=apikey`, put the key under **Authentication → Bearer token**. With `MCP_AUTH=oauth`, the Inspector runs the OAuth login itself (its *Auth* tab shows each discovery step, which is handy for debugging ChatGPT-style flows). Press **Connect**.
2. In the **Tools** tab, select `search_books`, fill the form generated from its JSON Schema, and press **Run**.
3. In the **Resources** tab, list `catalog://books`, or fill the template `books://{book_id}`.
4. In the **Prompts** tab, render `recommend_reading`.
5. The **History / Notifications** panes show the raw requests and responses.

Inspector v2 serves its UI and API on **one port, 6274**. Port 6275 is a sandbox for MCP Apps. The v1 proxy on port 6277 and the `MCP_PROXY_AUTH_TOKEN` variable no longer exist, so older tutorials don't match.

**Inspector CLI mode**, for scripts, CI and quick checks (verified with this repo):

```bash
npx @modelcontextprotocol/inspector --cli python server.py --method tools/list
npx @modelcontextprotocol/inspector --cli python server.py \
    --method tools/call --tool-name search_books --tool-arg query=rdf
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8000/mcp \
    --transport http --method tools/call --tool-name catalog_stats
npx @modelcontextprotocol/inspector --cli --config client-configs/inspector.config.json \
    --server book-catalog --method prompts/list
npx @modelcontextprotocol/inspector --cli --server-url http://localhost:8000/mcp --transport http \
    --header "Authorization: Bearer <key>" --method tools/list          # MCP_AUTH=apikey
```

There is also a terminal UI: `npx @modelcontextprotocol/inspector --tui`.

### 6.2 Inspector in Docker (no Node.js needed)

`docker compose up --build` starts both the server (HTTP, port 8000) and the Inspector (port 6274). Then:

1. `docker compose logs inspector` and open the printed link (`http://localhost:6274?...token...`).
2. Choose **Streamable HTTP** and connect to **`http://book-catalog:8000/mcp`**. The Inspector runs *inside* the Compose network, so it must use the service name; `localhost` there would be the Inspector container itself. Compose sets `MCP_ALLOWED_HOSTS=book-catalog` so the Host check accepts that name. Without it you'd get **421**.
3. Compose reads `.env`, so set `MCP_AUTH`/`MCP_API_KEYS` there and give the Inspector the bearer token.

### 6.3 Discovering public MCP servers in the browser

- **Official MCP Registry**: <https://registry.modelcontextprotocol.io>. This is the community metadata registry. It has a REST API (`/v0/servers`) that clients and Docker can consume.
- **Docker MCP Catalog**: <https://hub.docker.com/mcp>. It lists 300+ containerised, Docker-verified servers. It's the same catalog shown inside Docker Desktop.
- **Remote MCP servers** are just URLs (`https://…/mcp`). Paste one into the Inspector to explore it. Most require OAuth, which the Inspector handles in the browser.

---

## 7. Connecting the server to AI hosts and agents

Use absolute paths, and the Python interpreter from your virtualenv, wherever a host launches the server.

### Claude Desktop

Edit `claude_desktop_config.json` (Settings → Developer → Edit Config):

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

Copy the `mcpServers` block from `client-configs/claude_desktop_config.json` and fix the path. Restart Claude Desktop. The tools appear in the tools menu, the resources under "+", and the prompt as a slash command.

Claude Desktop's JSON config launches **local stdio** servers. To use the HTTP server with an API key, the sample config bridges through `npx mcp-remote … --header "Authorization:${AUTH_HEADER}"`. Remote servers with OAuth or no auth can instead be added as custom connectors in the app's settings, which work like ChatGPT's (public HTTPS URL; section 5).

### Claude Code

```bash
claude mcp add book-catalog -- python /abs/path/mcp-example/server.py   # stdio
claude mcp add --transport http book-catalog-http http://localhost:8000/mcp \
    --header "Authorization: Bearer $MCP_API_KEY"                         # if MCP_AUTH=apikey
claude mcp list
```

You can also copy `client-configs/claude-code.mcp.json` to `.mcp.json` at the project root, so the whole team shares the server. Inside Claude Code, `/mcp` shows the connection status.

### VS Code (agent mode / Copilot Chat)

Copy `client-configs/vscode.mcp.json` to `.vscode/mcp.json`. VS Code shows a **Start** code-lens above each server. Note that the top-level key in VS Code is `servers`, not `mcpServers`. The sample asks for the API key through an `inputs` password prompt, so the secret isn't stored in the repo.

### ChatGPT models from Python: LangChain and LangGraph

`langchain-agent/` connects an OpenAI model to **two** MCP servers: this one and `book-search` from `../pgvector-example` (optional). `mcp_langchain.py`, a small bridge of about 150 lines on top of the MCP SDK 2.3 `Client`, turns their tools into LangChain tools. There are two versions of the agent:

- a 10-line LangChain `create_agent`;
- a hand-built **LangGraph** graph with memory, MCP resources as context, the MCP prompt as a conversation starter, and **human approval before write tools**, driven by the servers' tool annotations.

It authenticates with the same API key (`MCP_API_KEY`) or an OAuth token. Setup, a run-through and offline tests are in [`langchain-agent/README.md`](langchain-agent/README.md).

```bash
python agent_langchain.py "Which books about RDF do you have?"
#   → tool call: semantic_search({'query': 'RDF'})      (or search_books, if book-search isn't running)
```

### Your own code

`client.py` is a complete client. The core of it is:

```python
from mcp import Client
async with Client("http://localhost:8000/mcp") as client:   # or StdioServerParameters(...)
    result = await client.call_tool("search_books", {"query": "rdf"})

# protected server: bring your own HTTP client with the Authorization header
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
async with create_mcp_http_client(headers={"Authorization": f"Bearer {key}"}) as http, \
           Client(streamable_http_client(url, http_client=http)) as client: ...
```

For tests you can even pass the server object itself (`Client(mcp)`), as `tests/test_server.py` does. That gives you a full protocol round-trip with no process and no socket.

---

## 8. Docker Desktop: MCP Toolkit, Gateway and Catalog

Docker Desktop (4.62 or later) includes the **MCP Toolkit**:

- **Catalog**: browse 300+ verified MCP servers (GitHub, Playwright, Postgres, DuckDuckGo…).
- **Profiles**: named sets of servers, with their configuration and secrets.
- **Gateway**: one MCP endpoint that fronts every server in a profile. Each server runs in its own isolated container, with no privileges, restricted network and limited resources.
- **Clients**: one-click connection of Claude Desktop, Claude Code, VS Code, Cursor and others to the Gateway.

```
AI client ──► MCP Gateway (docker mcp gateway run) ──► server containers (one per MCP server)
```

### 8.1 Using catalog servers through the UI

1. In Docker Desktop, open **MCP Toolkit** → **Catalog**. Search for a server, e.g. *DuckDuckGo*, open it to see its tools and config, and **add** it to a profile.
2. In **Profiles**, check each server's configuration and secrets, and toggle individual tools on or off.
3. In **Clients**, press **Connect** next to Claude Desktop, Claude Code or VS Code. Restart the client: it now sees a single server called `MCP_DOCKER` (the Gateway) that exposes every tool in the profile.

### 8.2 The same from the CLI (`docker mcp`)

```bash
docker mcp catalog server ls mcp/docker-mcp-catalog:latest --filter name=duckduckgo
docker mcp profile create --name course --id course \
    --server catalog://mcp/docker-mcp-catalog/duckduckgo
docker mcp client connect claude-code --profile course     # or vscode, claude-desktop, cursor…
docker mcp gateway run --profile course                    # stdio gateway (what clients launch)
docker mcp gateway run --profile course --port 8080 --transport streaming   # HTTP gateway
```

Any MCP client can use the Gateway manually with this configuration:

```json
{ "mcpServers": { "MCP_DOCKER": { "command": "docker",
  "args": ["mcp", "gateway", "run", "--profile", "course"] } } }
```

### 8.3 Adding *this* server to the Toolkit

The Gateway starts each server container and talks to it over **stdio**. That's why the image's default command is `--transport stdio`.

```bash
docker build -t book-catalog-mcp:latest .

# quick sanity check: a stdio server started by Docker (Ctrl+C to stop)
npx @modelcontextprotocol/inspector --cli docker run -i --rm book-catalog-mcp:latest --method tools/list

# add the local definition (docker-mcp-server.yaml) to a profile...
docker mcp profile server add course --server file://./docker-mcp-server.yaml
# ...or reference the image directly
docker mcp profile server add course --server docker://book-catalog-mcp:latest
```

The book-catalog tools now appear in Docker Desktop under the profile, and in every client connected to it. For a team, push the image to a registry and publish a **custom catalog** (`docker mcp catalog create …`), which colleagues import from **MCP Toolkit → Catalog → Import catalog**.

Without the Toolkit, any host can run the container directly. `client-configs/claude_desktop_config.json` includes a `book-catalog-docker` entry that does `docker run -i --rm book-catalog-mcp:latest`. The `-i` flag is essential, because it keeps stdin open for the protocol.

> The `docker mcp` CLI changes quickly. Older blog posts use `catalog fork`, `catalog add` or `server enable`, which the current profile-based CLI replaced. Use `docker mcp --help` and <https://docs.docker.com/ai/mcp-catalog-and-toolkit/> as the reference.

---

## 9. Exercises

1. Add a tool `books_by_year(start: int, end: int) -> list[Book]`. Check it in the Inspector, then ask Claude "which books were published after 2015?".
2. Mark `add_book` as non-read-only with `annotations=ToolAnnotations(readOnlyHint=False)` and see how hosts ask for confirmation.
3. Turn the catalog into an RDF graph and add a `sparql_query` tool (rdflib), linking MCP with the Web of Data.
4. Put the server behind a quick tunnel in `MCP_READ_ONLY=true` mode and add it to ChatGPT. Then switch to `MCP_AUTH=oauth` with a free Auth0 or Keycloak tenant and watch the OAuth discovery in the Inspector's Auth tab.
5. Start `../pgvector-example/mcp_search_server.py` next to this server and connect a host to both. Ask for "books about publishing data other sites can link to", then add a book and ask the host to `reindex` and find it by meaning.

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| Host shows the server as "failed" | Run the exact command from the config in a terminal. Use absolute paths and the virtualenv's Python. |
| Garbled messages / JSON parse errors over stdio | Something printed to stdout. Log to stderr instead (`logging` does by default). |
| `ModuleNotFoundError: mcp.server.fastmcp` | You have SDK v2. Use `from mcp.server import MCPServer` or pin `mcp<2`. |
| **421** Invalid Host header | The request came through a tunnel, proxy or Docker service name. Set `MCP_PUBLIC_URL` or `MCP_ALLOWED_HOSTS`. |
| **403** Invalid Origin | A web page on another origin. Add it to `MCP_CORS_ORIGINS`. |
| "blocked by CORS policy" / "Failed to fetch" in the browser | Same fix: `MCP_CORS_ORIGINS`. Check DevTools → Network → the `OPTIONS` request. |
| **401** Unauthorized | Missing or wrong `Authorization: Bearer …`. In OAuth mode, check `iss`/`aud`/`exp` of the token (paste it into jwt.io). |
| ChatGPT can't add the server | It needs a public **HTTPS** URL ending in `/mcp`, and OAuth or no auth (API keys aren't supported there). |
| OAuth works, then breaks the next day | The tunnel URL changed. Use a stable domain and update `MCP_PUBLIC_URL` and the IdP's audience. |
| Inspector says "unauthorized" | Open the link with `MCP_INSPECTOR_API_TOKEN` printed at start-up (or `docker compose logs inspector`). |
| Inspector in Compose can't reach the server | Use `http://book-catalog:8000/mcp`, not `localhost`. |

## References

- MCP specification and docs: <https://modelcontextprotocol.io>
- Python SDK: <https://github.com/modelcontextprotocol/python-sdk> · docs <https://py.sdk.modelcontextprotocol.io>
- MCP Inspector: <https://github.com/modelcontextprotocol/inspector>
- Docker MCP Catalog and Toolkit: <https://docs.docker.com/ai/mcp-catalog-and-toolkit/>
- MCP Registry: <https://registry.modelcontextprotocol.io>
- MCP authorization spec (OAuth 2.1, protected resource metadata): <https://modelcontextprotocol.io/specification>
- ChatGPT developer mode and MCP apps: <https://help.openai.com/en/articles/12584461-developer-mode-and-mcp-apps-in-chatgpt>
