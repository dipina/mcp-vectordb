"""Settings shared by both agents: which MCP servers to use and which LLM.

The agents use two MCP servers that work on the same books:

* ``book-catalog`` (``../server.py``): owns the catalog; keyword search, stats,
  ``add_book``, the ``catalog://books`` resource and the ``recommend_reading`` prompt.
* ``book-search`` (``../../pgvector-example/mcp_search_server.py``): search by
  meaning over the same books (pgvector) and ``reindex``. Optional: if it is not
  running, the agents work with the catalog alone.

Everything is configured with environment variables or ``.env`` (see ``.env.example``).
"""

from __future__ import annotations

import os
import ssl
import sys
import tempfile
from pathlib import Path
from typing import Any

from mcp import StdioServerParameters
from mcp_langchain import Connection, MCPServers

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
# Repository root, two levels up. Use .parent, not .parents[1]: in the Docker image the
# code sits in /app, which has only one parent ("/"), so .parents[1] raises IndexError.
# There the stdio paths below are unused (the agent talks to the servers over HTTP) and
# the settings arrive as environment variables from docker compose, not from .env files.
REPO_ROOT = SERVER_DIR.parent
SEARCH_DIR = REPO_ROOT / "pgvector-example"
CATALOG = "book-catalog"
SEARCH = "book-search"


ENV_FILES = (HERE / ".env", REPO_ROOT / ".env")  # agent overrides, then repository root


def load_dotenv(paths: tuple[Path, ...] = ENV_FILES) -> None:
    """Load KEY=VALUE pairs from the ``.env`` files without overriding real env variables.

    The shared settings (``OPENAI_API_KEY``, ``OPENAI_MODEL``…) live in the repository
    root ``.env``; ``langchain-agent/.env`` can override them for the agent only.

    Args:
        paths: Files to read if present, highest priority first.
    """
    for path in paths:
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.split(" #", 1)[0].strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# Same helper as pgvector-example/settings.py (each image only contains its own folder).
def use_extra_ca_certs(base_bundle: str | None = None) -> str | None:
    """Trust extra root CAs on top of the system ones, e.g. a proxy that re-signs HTTPS.

    University/corporate proxies and some antivirus products decrypt HTTPS and re-sign
    it with their own root certificate. Windows trusts that certificate (and Python on
    Windows uses the Windows store), but a Linux container does not, so calls to OpenAI
    fail with "self-signed certificate in certificate chain". Docker Compose mounts the
    repository's ``certs/`` folder at ``/certs`` and sets ``EXTRA_CA_CERTS_DIR=/certs``;
    this function then writes a bundle (system CAs + every ``*.crt``/``*.pem``/``*.cer``
    there, PEM or DER) and points ``SSL_CERT_FILE`` at it. The OpenAI SDK's HTTP client
    (httpx/httpcore) and psycopg's TLS honour ``SSL_CERT_FILE``.

    Args:
        base_bundle: CA file to extend; defaults to the system bundle (or certifi's).

    Returns:
        Path of the combined bundle, or None when nothing was done.
    """
    folder = os.environ.get("EXTRA_CA_CERTS_DIR", "")
    if not folder or os.environ.get("SSL_CERT_FILE") or not Path(folder).is_dir():
        return None
    extras = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".crt", ".pem", ".cer"})
    if not extras:
        return None
    if base_bundle is None:
        base_bundle = ssl.get_default_verify_paths().openssl_cafile
        if not os.path.isfile(base_bundle):
            import certifi

            base_bundle = certifi.where()
    pems = [Path(base_bundle).read_text(encoding="utf-8")]
    for path in extras:
        data = path.read_bytes()
        pems.append(data.decode("utf-8", "replace") if b"-----BEGIN CERTIFICATE-----" in data
                    else ssl.DER_cert_to_PEM_cert(data))       # binary .cer exported from Windows
    bundle = Path(tempfile.gettempdir()) / "ca-bundle-with-extras.pem"
    bundle.write_text("\n".join(pems), encoding="utf-8")
    os.environ["SSL_CERT_FILE"] = str(bundle)
    print(f"[certs] trusting {len(extras)} extra CA certificate(s) from {folder}", file=sys.stderr)
    return str(bundle)



use_extra_ca_certs()


def _stdio(script: Path, env_keys: tuple[str, ...]) -> StdioServerParameters:
    """Launch parameters for a server script, using this same Python.

    The stdio client starts the server with a *minimal* environment (PATH, HOME…),
    not yours, so the variables the server reads are forwarded explicitly.

    Args:
        script: Server script to run.
        env_keys: Environment variables to forward.

    Returns:
        Parameters for ``mcp.Client``.
    """
    return StdioServerParameters(command=sys.executable, args=[str(script)], cwd=str(script.parent),
                                 env={k: os.environ[k] for k in env_keys if k in os.environ})


def connections() -> dict[str, Connection]:
    """Describe how to reach both servers.

    * ``MCP_TRANSPORT=http`` (default): catalog at ``MCP_URL`` (with ``MCP_API_KEY`` or
      ``MCP_BEARER_TOKEN`` if set), search at ``SEARCH_MCP_URL``.
    * ``MCP_TRANSPORT=stdio``: both servers are launched as subprocesses.

    Set ``SEARCH_MCP_URL=`` (empty) to use the catalog alone.

    Returns:
        Server name → connection.
    """
    load_dotenv()
    search_url = os.environ.get("SEARCH_MCP_URL", "http://localhost:8001/mcp")
    if os.environ.get("MCP_TRANSPORT", "http").lower() == "stdio":
        conns = {CATALOG: Connection(_stdio(SERVER_DIR / "server.py", ("BOOKS_FILE", "MCP_READ_ONLY")))}
        if search_url:
            conns[SEARCH] = Connection(_stdio(SEARCH_DIR / "mcp_search_server.py",
                                              ("DATABASE_URL", "EMBEDDER", "BOOKS_FILE", "HF_HOME",
                                               "OPENAI_API_KEY", "OPENAI_EMBEDDING_MODEL")),
                                       optional=True)
        return conns
    token = os.environ.get("MCP_BEARER_TOKEN") or os.environ.get("MCP_API_KEY") or None
    conns = {CATALOG: Connection(os.environ.get("MCP_URL", "http://localhost:8000/mcp"), token=token)}
    if search_url:
        conns[SEARCH] = Connection(search_url, optional=True)
    return conns


def mcp_client() -> MCPServers:
    """Both servers as one toolbox.

    Returns:
        An ``MCPServers`` exposing ``get_tools``, ``read_resource`` and ``get_prompt``.
    """
    return MCPServers(connections())


def chat_model() -> Any:
    """The ChatGPT model used by the agents (OpenAI API, function calling).

    Returns:
        A ``ChatOpenAI`` instance.

    Raises:
        SystemExit: If ``OPENAI_API_KEY`` is missing.
    """
    load_dotenv()
    if os.environ.get("OPENAI_API_KEY", "").strip() in {"", "sk-..."}:  # unset, empty or the placeholder
        raise SystemExit("Set OPENAI_API_KEY in the repository root .env (copy .env.example) or in your shell.")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=os.environ.get("OPENAI_MODEL", "gpt-5.4-mini"), temperature=0)


def _leaf_errors(exc: BaseException) -> list[BaseException]:
    """Flatten nested ExceptionGroups (anyio wraps transport errors in them).

    Args:
        exc: Any exception.

    Returns:
        The innermost exceptions.
    """
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for sub in exc.exceptions for leaf in _leaf_errors(sub)]
    return [exc]


async def load_tools(client: MCPServers) -> list[Any]:
    """Fetch the MCP tools, translating catalog connection failures into actionable messages.

    Args:
        client: The servers.

    Returns:
        LangChain tools.

    Raises:
        RuntimeError: With a hint about which setting to fix.
    """
    try:
        return await client.get_tools()
    except BaseException as exc:  # noqa: BLE001 - re-raised with context
        for leaf in _leaf_errors(exc):
            status = getattr(getattr(leaf, "response", None), "status_code", None)
            if status == 401:
                raise RuntimeError("MCP server answered 401 Unauthorized: set MCP_API_KEY (apikey mode) "
                                   "or MCP_BEARER_TOKEN (oauth mode) to a valid value.") from exc
            if status in (403, 421):
                raise RuntimeError(f"MCP server answered {status}: Host/Origin not allowed. Add the host to "
                                   "MCP_ALLOWED_HOSTS or set MCP_PUBLIC_URL on the server.") from exc
            if type(leaf).__name__ in {"ConnectError", "ConnectTimeout"}:
                raise RuntimeError(f"Cannot reach {os.environ.get('MCP_URL', 'http://localhost:8000/mcp')}: "
                                   "is the Book Catalog running (python server.py --transport http)?") from exc
        raise
