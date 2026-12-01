"""Serve the Book Catalog MCP server over HTTP so websites, agents and ChatGPT can use it.

Plain ``mcp.run(transport="streamable-http")`` is fine on localhost, but as soon
as something *else* talks to the server you hit four separate access problems.
Each one has its own setting here (all read from environment variables / ``.env``):

=====================  ==========================================  ===========================
Problem                Typical symptom                             Setting
=====================  ==========================================  ===========================
DNS-rebinding guard    ``421 Misdirected`` / ``403 Invalid Host``   ``MCP_ALLOWED_HOSTS``,
(Host/Origin check)    behind a tunnel, proxy or other web origin  ``MCP_PUBLIC_URL``
CORS (browsers only)   "blocked by CORS policy" in the console     ``MCP_CORS_ORIGINS``
Authentication         ``401 Unauthorized``                        ``MCP_AUTH`` +
                                                                   ``MCP_API_KEYS`` / ``OAUTH_*``
Public reachability    ChatGPT: "couldn't connect to server"       HTTPS tunnel or deployment
=====================  ==========================================  ===========================

Auth modes (``MCP_AUTH``):

* ``none``   - open endpoint. Only for localhost or a read-only public demo.
* ``apikey`` - static secrets sent as ``Authorization: Bearer <key>`` (or
  ``X-API-Key``). Works for your own web page, LangChain/LangGraph, the
  Inspector, Claude Code, curl... but **not** for ChatGPT's connector UI, which
  only offers OAuth or no authentication.
* ``oauth``  - the server is an OAuth 2.1 *resource server*: it validates JWT
  access tokens issued by an external identity provider (Auth0, Keycloak,
  Entra ID, Cognito...) and publishes ``/.well-known/oauth-protected-resource``
  so clients such as ChatGPT and Claude can discover where to log in.

The same port also serves a RESTful view of the catalog at ``/api`` (see
``catalog_rest.py``), protected by the same auth mode and host allow-list, with
Swagger UI at ``/api/docs``.

Run with ``python server.py --transport http`` (or ``python web.py``).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen

import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import TransportSecuritySettings
from catalog_rest import build_rest_app
from server import build_server

logger = logging.getLogger("book-catalog.web")
WEB_CLIENT_DIR: Path = Path(__file__).with_name("webclient")
MCP_PATH: str = "/mcp"
REST_PATH: str = "/api"
LOCAL_HOSTS: list[str] = ["127.0.0.1", "localhost", "[::1]"]


def _csv(name: str) -> list[str]:
    """Read a comma-separated environment variable.

    Args:
        name: Variable name.

    Returns:
        Non-empty, stripped items.
    """
    return [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]


def _truthy(name: str) -> bool:
    """Interpret an environment variable as a boolean flag.

    Args:
        name: Variable name.

    Returns:
        True for 1/true/yes/on.
    """
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class WebSettings:
    """Everything that controls how the server is exposed over HTTP."""

    host: str = "127.0.0.1"
    port: int = 8000
    public_url: str | None = None                 # e.g. https://books.example.org
    auth_mode: str = "none"                       # none | apikey | oauth
    api_keys: list[str] = field(default_factory=list)
    cors_origins: list[str] = field(default_factory=list)
    allowed_hosts: list[str] = field(default_factory=list)
    read_only: bool = False
    serve_web_client: bool = True
    oauth_issuer: str | None = None
    oauth_audience: str | None = None
    oauth_jwks_url: str | None = None
    oauth_scopes: list[str] = field(default_factory=list)

    @classmethod
    def from_env(cls) -> WebSettings:
        """Build settings from environment variables (see ``.env.example``).

        Returns:
            The resolved settings.

        Raises:
            ValueError: On an inconsistent configuration (e.g. apikey without keys).
        """
        api_keys = _csv("MCP_API_KEYS")
        settings = cls(
            host=os.environ.get("MCP_HOST", "127.0.0.1"),
            port=int(os.environ.get("MCP_PORT", "8000")),
            public_url=(os.environ.get("MCP_PUBLIC_URL") or "").rstrip("/") or None,
            auth_mode=os.environ.get("MCP_AUTH", "apikey" if api_keys else "none").lower(),
            api_keys=api_keys,
            cors_origins=_csv("MCP_CORS_ORIGINS"),
            allowed_hosts=_csv("MCP_ALLOWED_HOSTS"),
            read_only=_truthy("MCP_READ_ONLY"),
            serve_web_client=not _truthy("MCP_NO_WEB_CLIENT"),
            oauth_issuer=os.environ.get("OAUTH_ISSUER") or None,
            oauth_audience=os.environ.get("OAUTH_AUDIENCE") or None,
            oauth_jwks_url=os.environ.get("OAUTH_JWKS_URL") or None,
            oauth_scopes=_csv("OAUTH_REQUIRED_SCOPES"),
        )
        settings.validate()
        return settings

    @property
    def resource_url(self) -> str:
        """Canonical URL of the MCP endpoint (used as OAuth audience/resource)."""
        local = self.host in ("0.0.0.0", "::", "127.0.0.1", "::1")
        base = self.public_url or f"http://{'localhost' if local else self.host}:{self.port}"
        return base + MCP_PATH

    def validate(self) -> None:
        """Fail fast on unsafe or incomplete settings.

        Raises:
            ValueError: Describing what to fix.
        """
        if self.auth_mode not in {"none", "apikey", "oauth"}:
            raise ValueError("MCP_AUTH must be none, apikey or oauth")
        if self.auth_mode == "apikey" and not self.api_keys:
            raise ValueError("MCP_AUTH=apikey needs MCP_API_KEYS=key1,key2")
        if self.auth_mode == "oauth" and not self.oauth_issuer:
            raise ValueError("MCP_AUTH=oauth needs OAUTH_ISSUER (your identity provider URL)")
        if self.auth_mode == "oauth" and not self.public_url and self.host not in ("127.0.0.1", "localhost"):
            raise ValueError("MCP_AUTH=oauth on a non-local host needs MCP_PUBLIC_URL")
        exposed = self.host not in ("127.0.0.1", "localhost", "::1") or self.public_url
        if exposed and self.auth_mode == "none" and not self.read_only:
            logger.warning("Server is reachable from outside WITHOUT authentication and "
                           "with write tools enabled. Set MCP_READ_ONLY=true or MCP_AUTH.")

    def rest_allowed_hosts(self) -> list[str]:
        """Host names the REST API accepts: the same list as the MCP endpoint.

        Returns:
            Host names (``["*"]`` when the DNS-rebinding check is switched off).
        """
        if "*" in self.allowed_hosts or "*" in self.cors_origins:
            return ["*"]
        hosts = LOCAL_HOSTS + list(self.allowed_hosts)
        if self.public_url:
            hosts.append(urlparse(self.public_url).netloc)
        return hosts

    def transport_security(self) -> TransportSecuritySettings:
        """DNS-rebinding protection that also accepts the public host and web origins.

        The SDK only enables this guard automatically when bound to localhost,
        and then rejects every other ``Host``/``Origin``. We keep it on, but list
        the extra names (tunnel/proxy hostname, allowed web origins).

        Returns:
            Settings passed to ``streamable_http_app``.
        """
        hosts = [f"{h}:*" for h in LOCAL_HOSTS] + LOCAL_HOSTS
        origins = [f"http://{h}:*" for h in LOCAL_HOSTS]
        extra_hosts = list(self.allowed_hosts)
        if self.public_url:
            extra_hosts.append(urlparse(self.public_url).netloc)
            origins.append(self.public_url)
        for h in extra_hosts:
            hosts += [h, f"{h}:*"] if ":" not in h else [h]
        origins += [o for o in self.cors_origins if o != "*"]
        if "*" in self.allowed_hosts or "*" in self.cors_origins:
            # Explicit opt-out (e.g. behind a reverse proxy that already filters hosts).
            return TransportSecuritySettings(enable_dns_rebinding_protection=False)
        return TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                         allowed_hosts=hosts, allowed_origins=origins)


class APIKeyMiddleware:
    """Require a static API key on the MCP endpoint (pure ASGI middleware).

    Accepts ``Authorization: Bearer <key>`` or ``X-API-Key: <key>``. Keys are
    compared in constant time. CORS preflight (OPTIONS) is never blocked: it is
    answered by the outer CORS middleware before reaching this one.
    """

    def __init__(self, app: ASGIApp, keys: list[str], protected_prefix: str = MCP_PATH) -> None:
        """Wrap an ASGI app.

        Args:
            app: The inner application.
            keys: Accepted secrets.
            protected_prefix: Only paths starting with this prefix need a key.
        """
        self.app = app
        self.keys = [k.encode() for k in keys]
        self.prefix = protected_prefix

    def _authorised(self, headers: dict[bytes, bytes]) -> bool:
        """Check the request headers for a valid key.

        Args:
            headers: Lower-cased raw ASGI headers.

        Returns:
            True if a configured key was presented.
        """
        presented = headers.get(b"x-api-key", b"")
        auth = headers.get(b"authorization", b"")
        if auth[:7].lower() == b"bearer ":
            presented = auth[7:].strip()
        return bool(presented) and any(hmac.compare_digest(presented, k) for k in self.keys)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """ASGI entry point."""
        if (scope["type"] == "http" and scope["path"].startswith(self.prefix)
                and scope["method"] != "OPTIONS"
                and not self._authorised(dict(scope["headers"]))):
            # Body shaped as a JSON-RPC error: MCP SDK clients surface its message
            # to the user instead of a generic "Server returned an error response".
            response = JSONResponse(
                {"jsonrpc": "2.0", "id": None,
                 "error": {"code": -32001, "message": "Unauthorized: send 'Authorization: Bearer <API key>' "
                                                      "(the server's MCP_API_KEYS)."}},
                status_code=401, headers={"WWW-Authenticate": 'Bearer realm="book-catalog"'})
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


class JWTTokenVerifier:
    """Validate OAuth access tokens (JWT) issued by an external identity provider.

    The signing keys are fetched from the provider's JWKS endpoint; issuer,
    audience (this server's resource URL or ``OAUTH_AUDIENCE``) and expiry are
    checked by PyJWT. Opaque (non-JWT) tokens would need token introspection
    (RFC 7662) instead.
    """

    def __init__(self, issuer: str, audience: str, jwks_url: str | None = None,
                 algorithms: tuple[str, ...] = ("RS256", "ES256", "PS256")) -> None:
        """Configure the verifier.

        Args:
            issuer: Expected ``iss`` claim, e.g. ``https://tenant.eu.auth0.com/``.
            audience: Expected ``aud`` claim.
            jwks_url: JWKS endpoint; discovered from the issuer metadata if omitted.
            algorithms: Accepted signature algorithms (never "none"/HS*).
        """
        import jwt  # PyJWT, imported lazily so the other modes don't need it

        self._jwt = jwt
        self.issuer = issuer
        self.audience = audience
        self.algorithms = list(algorithms)
        self._jwks_url = jwks_url
        self._client: Any = None

    def _jwks_client(self) -> Any:
        """Create (once) the cached JWKS client, discovering the URL if needed.

        Returns:
            A ``jwt.PyJWKClient``.
        """
        if self._client is None:
            url = self._jwks_url
            if not url:
                base = self.issuer.rstrip("/")
                for suffix in ("/.well-known/openid-configuration", "/.well-known/oauth-authorization-server"):
                    try:
                        with urlopen(base + suffix, timeout=10) as resp:  # noqa: S310 - https issuer URL
                            url = json.load(resp)["jwks_uri"]
                            break
                    except Exception:  # try the next well-known document
                        continue
            if not url:
                raise RuntimeError(f"Could not discover jwks_uri for issuer {self.issuer}")
            self._client = self._jwt.PyJWKClient(url, cache_keys=True)
        return self._client

    def _decode(self, token: str) -> dict[str, Any]:
        """Verify signature and standard claims (blocking).

        Args:
            token: The raw bearer token.

        Returns:
            The verified claims.
        """
        key = self._jwks_client().get_signing_key_from_jwt(token)
        return self._jwt.decode(token, key.key, algorithms=self.algorithms,
                                audience=self.audience, issuer=self.issuer,
                                options={"require": ["exp", "iss", "aud"]})

    async def verify_token(self, token: str) -> AccessToken | None:
        """Implement the SDK's ``TokenVerifier`` protocol.

        Args:
            token: Bearer token from the ``Authorization`` header.

        Returns:
            Access information, or ``None`` (-> HTTP 401) if the token is invalid.
        """
        try:
            claims = await asyncio.to_thread(self._decode, token)
        except Exception as exc:
            logger.info("Rejected token: %s", exc)
            return None
        scopes = claims.get("scope", "").split() or list(claims.get("scp", []) or [])
        return AccessToken(token=token, client_id=str(claims.get("azp") or claims.get("client_id") or claims.get("sub")),
                           scopes=scopes, expires_at=claims.get("exp"), subject=claims.get("sub"),
                           resource=self.audience, claims=claims)


def build_app(settings: WebSettings | None = None) -> Starlette:
    """Assemble the ASGI application: MCP endpoint, REST API + security layers + web client.

    Layers on ``/mcp``, outermost first: CORS -> API key (apikey mode) -> SDK auth
    (oauth mode) -> DNS-rebinding check -> MCP Streamable HTTP handler.
    ``/api`` (REST) sits behind CORS and checks host, API key or OAuth token itself.

    Args:
        settings: Explicit settings; read from the environment if omitted.

    Returns:
        A Starlette application ready for uvicorn.
    """
    settings = settings or WebSettings.from_env()
    verifier, auth = None, None
    if settings.auth_mode == "oauth":
        audience = settings.oauth_audience or settings.resource_url
        verifier = JWTTokenVerifier(settings.oauth_issuer or "", audience, settings.oauth_jwks_url)
        auth = AuthSettings(issuer_url=settings.oauth_issuer, resource_server_url=settings.resource_url,
                            validate_token_resource=True,  # refuse tokens minted for another resource
                            required_scopes=settings.oauth_scopes or None)

    server = build_server(read_only=settings.read_only, token_verifier=verifier, auth=auth)
    app = server.streamable_http_app(streamable_http_path=MCP_PATH, host=settings.host,
                                     transport_security=settings.transport_security())

    async def health(_: Request) -> JSONResponse:
        """Unauthenticated liveness probe (useful for tunnels, Docker, load balancers)."""
        return JSONResponse({"status": "ok", "auth": settings.auth_mode, "read_only": settings.read_only,
                             "mcp_endpoint": settings.resource_url, "rest_docs": REST_PATH + "/docs"})

    app.router.routes.append(Route("/healthz", health))
    # REST + OpenAPI (Swagger UI at /api/docs). Added before the "/" mount, which
    # would otherwise answer every path, /api included.
    rest = build_rest_app(read_only=settings.read_only,
                          api_keys=settings.api_keys if settings.auth_mode == "apikey" else [],
                          token_verifier=verifier, required_scopes=settings.oauth_scopes,
                          allowed_hosts=settings.rest_allowed_hosts())
    app.router.routes.append(Mount(REST_PATH, app=rest, name="rest"))
    if settings.serve_web_client and WEB_CLIENT_DIR.is_dir():
        # Same origin as /mcp -> the bundled page needs no CORS at all.
        app.router.routes.append(Mount("/", StaticFiles(directory=WEB_CLIENT_DIR, html=True), name="web"))

    if settings.auth_mode == "apikey":
        app.add_middleware(APIKeyMiddleware, keys=settings.api_keys)
    if settings.cors_origins:
        # Added last = outermost, so preflight OPTIONS requests are answered before auth.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "Accept", "X-API-Key", "Mcp-Session-Id",
                           "MCP-Protocol-Version", "Last-Event-ID"],
            expose_headers=["Mcp-Session-Id", "MCP-Protocol-Version", "WWW-Authenticate"],
            allow_credentials=False,  # bearer tokens, not cookies
            max_age=600,
        )
    return app


def load_dotenv(path: Path = Path(__file__).with_name(".env")) -> None:
    """Minimal ``.env`` loader (KEY=VALUE lines); real env variables take precedence.

    Args:
        path: File to read if it exists.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def run(host: str | None = None, port: int | None = None) -> None:
    """Start uvicorn with settings from the environment (CLI values win).

    Args:
        host: Bind address override.
        port: Port override.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()
    if host:
        os.environ["MCP_HOST"] = host
    if port:
        os.environ["MCP_PORT"] = str(port)
    settings = WebSettings.from_env()
    logger.info("MCP endpoint %s | auth=%s | read_only=%s | CORS=%s", settings.resource_url,
                settings.auth_mode, settings.read_only, settings.cors_origins or "same-origin only")
    shown_host = "localhost" if settings.host in ("0.0.0.0", "::") else settings.host
    logger.info("REST API + Swagger UI: http://%s:%s%s/docs", shown_host, settings.port, REST_PATH)
    if settings.serve_web_client:
        logger.info("Browser client: http://%s:%s/", shown_host, settings.port)
    uvicorn.run(build_app(settings), host=settings.host, port=settings.port,
                proxy_headers=True, forwarded_allow_ips=os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1"))


if __name__ == "__main__":
    run()
