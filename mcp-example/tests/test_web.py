"""HTTP-layer tests: auth modes, CORS preflight, DNS-rebinding settings, web client."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
import web  # noqa: E402

HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                   "clientInfo": {"name": "pytest", "version": "0"}}}


@pytest.fixture(autouse=True)
def temp_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never touch the real books.json."""
    data = tmp_path / "books.json"
    shutil.copy(ROOT / "books.json", data)
    monkeypatch.setattr(server, "DATA_FILE", data)


def client_for(**kwargs: Any) -> TestClient:
    """Build a TestClient around the app with explicit settings."""
    return TestClient(web.build_app(web.WebSettings(**kwargs)), base_url="http://localhost:8000")


def call_tools_list(client: TestClient, extra: dict[str, str] | None = None) -> Any:
    """Initialise a session and list tools; return the tools/list response."""
    h = {**HEADERS, **(extra or {})}
    r = client.post("/mcp", json=INIT, headers=h)
    assert r.status_code == 200, r.text
    h |= {"Mcp-Session-Id": r.headers["mcp-session-id"], "MCP-Protocol-Version": "2025-11-25"}
    client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}, headers=h)
    return client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=h)


def tool_names(response: Any) -> set[str]:
    """Extract tool names from an SSE or JSON tools/list response."""
    import json
    body = response.text
    data = [line[5:] for line in body.splitlines() if line.startswith("data:")] or [body]
    return {t["name"] for t in json.loads(data[-1])["result"]["tools"]}


def test_no_auth_and_web_client_served() -> None:
    with client_for() as c:
        assert "MCP web client" in c.get("/").text
        assert c.get("/healthz").json()["auth"] == "none"
        assert tool_names(call_tools_list(c)) == {"search_books", "catalog_stats", "add_book"}


def test_read_only_hides_write_tool() -> None:
    with client_for(read_only=True) as c:
        assert "add_book" not in tool_names(call_tools_list(c))


def test_api_key_required_and_accepted() -> None:
    with client_for(auth_mode="apikey", api_keys=["s3cret"]) as c:
        r = c.post("/mcp", json=INIT, headers=HEADERS)
        assert r.status_code == 401 and r.headers["www-authenticate"].startswith("Bearer")
        assert c.post("/mcp", json=INIT, headers={**HEADERS, "Authorization": "Bearer wrong"}).status_code == 401
        assert tool_names(call_tools_list(c, {"Authorization": "Bearer s3cret"}))
        assert tool_names(call_tools_list(c, {"X-API-Key": "s3cret"}))
        assert c.get("/healthz").status_code == 200  # probe stays public


def test_cors_preflight_passes_before_auth() -> None:
    origin = "https://course.example.org"
    with client_for(auth_mode="apikey", api_keys=["k"], cors_origins=[origin]) as c:
        r = c.options("/mcp", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                       "Access-Control-Request-Headers": "authorization,content-type,mcp-session-id"})
        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] == origin
        assert "authorization" in r.headers["access-control-allow-headers"].lower()
        r = call_tools_list(c, {"Authorization": "Bearer k", "Origin": origin})
        assert r.headers["access-control-allow-origin"] == origin
        assert "mcp-session-id" in r.headers["access-control-expose-headers"].lower()


def test_foreign_origin_and_host_rejected_unless_allowed() -> None:
    with client_for() as c:
        r = c.post("/mcp", json=INIT, headers={**HEADERS, "Origin": "https://evil.example"})
        assert r.status_code == 403
    with TestClient(web.build_app(web.WebSettings()), base_url="http://abc.trycloudflare.com") as c:
        assert c.post("/mcp", json=INIT, headers=HEADERS).status_code == 421
    settings = web.WebSettings(public_url="https://abc.trycloudflare.com")
    with TestClient(web.build_app(settings), base_url="https://abc.trycloudflare.com") as c:
        assert c.post("/mcp", json=INIT, headers=HEADERS).status_code == 200


def test_oauth_mode_validates_jwt_and_publishes_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    jwt = pytest.importorskip("jwt")
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    issuer, resource = "https://idp.example.org/", "http://localhost:8000/mcp"

    class FakeJWKS:  # stands in for the identity provider's JWKS endpoint
        def get_signing_key_from_jwt(self, _token: str) -> Any:
            return type("K", (), {"key": key.public_key()})()

    monkeypatch.setattr(web.JWTTokenVerifier, "_jwks_client", lambda self: FakeJWKS())

    def token(**claims: Any) -> str:
        base = {"iss": issuer, "aud": resource, "sub": "student-1", "exp": int(time.time()) + 300,
                "scope": "books:read"}
        return jwt.encode(base | claims, key, algorithm="RS256")

    with client_for(auth_mode="oauth", oauth_issuer=issuer, oauth_scopes=["books:read"]) as c:
        meta = c.get("/.well-known/oauth-protected-resource/mcp").json()
        assert meta["authorization_servers"] == [issuer] and meta["resource"] == resource
        r = c.post("/mcp", json=INIT, headers=HEADERS)
        assert r.status_code == 401 and "resource_metadata" in r.headers["www-authenticate"]
        assert tool_names(call_tools_list(c, {"Authorization": f"Bearer {token()}"}))
        for bad in (token(aud="https://other/mcp"), token(exp=int(time.time()) - 10), token(scope="other")):
            assert c.post("/mcp", json=INIT, headers={**HEADERS, "Authorization": f"Bearer {bad}"}).status_code in (401, 403)


def test_settings_validation() -> None:
    with pytest.raises(ValueError):
        web.WebSettings(auth_mode="apikey").validate()
    with pytest.raises(ValueError):
        web.WebSettings(auth_mode="oauth").validate()
