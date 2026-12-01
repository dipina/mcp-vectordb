"""REST interface of the Book Catalog (``/api``): endpoints, Swagger, auth, host check."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
import web  # noqa: E402
from mcp.server.auth.provider import AccessToken  # noqa: E402

NEW_BOOK = {"title": "Linked Data", "author": "David Wood", "year": 2014,
            "topics": ["Linked Data", "rdf"], "description": "Publishing structured data on the Web."}


@pytest.fixture(autouse=True)
def temp_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never touch the real books.json."""
    data = tmp_path / "books.json"
    shutil.copy(ROOT / "books.json", data)
    monkeypatch.setattr(server, "DATA_FILE", data)


def client_for(**kwargs: Any) -> TestClient:
    """TestClient around the full app (MCP + REST + web client) with explicit settings."""
    return TestClient(web.build_app(web.WebSettings(**kwargs)), base_url="http://localhost:8000")


def test_swagger_ui_and_openapi_spec() -> None:
    with client_for() as c:
        assert "swagger-ui" in c.get("/api/docs").text
        spec = c.get("/api/openapi.json").json()
    assert spec["info"]["title"] == "Book Catalog REST API"
    assert set(spec["paths"]) == {"/books", "/books/search", "/books/{book_id}", "/stats"}
    assert set(spec["paths"]["/books"]) == {"get", "post"}


def test_read_endpoints_match_the_mcp_functions() -> None:
    with client_for() as c:
        books = c.get("/api/books").json()
        assert [b["id"] for b in books] == [b.id for b in server.load_books()]
        assert c.get("/api/books/b3").json()["title"] == "Learning SPARQL"
        assert c.get("/api/books/nope").status_code == 404
        hits = c.get("/api/books/search", params={"q": "sparql"}).json()
        assert hits[0]["id"] == "b3"
        assert c.get("/api/books/search", params={"q": ""}).status_code == 422
        assert c.get("/api/stats").json() == server.catalog_stats().model_dump()


def test_add_book_then_duplicate() -> None:
    with client_for() as c:
        created = c.post("/api/books", json=NEW_BOOK)
        assert created.status_code == 201
        book = created.json()
        assert book["topics"] == ["linked data", "rdf"]
        assert c.get(f"/api/books/{book['id']}").json()["title"] == "Linked Data"
        assert c.post("/api/books", json=NEW_BOOK).status_code == 409
        assert c.post("/api/books", json={"title": "x"}).status_code == 422


def test_read_only_hides_post() -> None:
    with client_for(read_only=True) as c:
        assert c.post("/api/books", json=NEW_BOOK).status_code == 405
        assert "post" not in c.get("/api/openapi.json").json()["paths"]["/books"]


def test_api_key_mode_protects_rest_but_not_docs() -> None:
    with client_for(auth_mode="apikey", api_keys=["s3cret"]) as c:
        assert c.get("/api/docs").status_code == 200          # docs stay readable
        spec = c.get("/api/openapi.json").json()
        assert {"HTTPBearer", "APIKeyHeader"} <= set(spec["components"]["securitySchemes"])
        denied = c.get("/api/books")
        assert denied.status_code == 401 and "WWW-Authenticate" in denied.headers
        assert c.get("/api/books", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.get("/api/books", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/api/books", headers={"X-API-Key": "s3cret"}).status_code == 200


class FakeVerifier:
    """Token verifier accepting only 'good' (with scope 'books:read')."""

    async def verify_token(self, token: str) -> AccessToken | None:
        if token != "good":
            return None
        return AccessToken(token=token, client_id="test", scopes=["books:read"])


def test_oauth_mode_uses_the_token_verifier() -> None:
    from catalog_rest import build_rest_app

    app = build_rest_app(token_verifier=FakeVerifier(), required_scopes=["books:read"])
    with TestClient(app) as c:
        assert c.get("/books").status_code == 401
        assert c.get("/books", headers={"Authorization": "Bearer bad"}).status_code == 401
        assert c.get("/books", headers={"Authorization": "Bearer good"}).status_code == 200
    strict = build_rest_app(token_verifier=FakeVerifier(), required_scopes=["books:write"])
    with TestClient(strict) as c:
        assert c.get("/books", headers={"Authorization": "Bearer good"}).status_code == 403


def test_unknown_host_is_rejected_like_on_mcp() -> None:
    app = web.build_app(web.WebSettings())
    with TestClient(app, base_url="http://evil.example:8000") as c:
        assert c.get("/api/books").status_code == 400
    with TestClient(web.build_app(web.WebSettings(allowed_hosts=["book-catalog"])),
                    base_url="http://book-catalog:8000") as c:
        assert c.get("/api/books").status_code == 200


def test_web_client_and_mcp_still_served() -> None:
    with client_for() as c:
        assert "MCP web client" in c.get("/").text
        assert c.get("/healthz").json()["rest_docs"] == "/api/docs"
        assert c.post("/mcp", json={}).status_code != 404
