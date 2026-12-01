"""REST interface of the Book Search service (``/api`` on port 8001), next to ``/mcp``."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import mcp_search_server


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Client for the full HTTP app (MCP + REST), as served by ``--transport http``."""
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    return TestClient(mcp_search_server.build_http_app(), base_url="http://localhost:8001")


@pytest.mark.no_db
def test_swagger_ui_and_openapi_spec(client: TestClient) -> None:
    assert "swagger-ui" in client.get("/api/docs").text
    spec = client.get("/api/openapi.json").json()
    assert spec["info"]["title"] == "Book Search REST API"
    assert set(spec["paths"]) == {"/search", "/reindex"}


def test_search_returns_ranked_books_with_catalog_links(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": "SPARQL query language for RDF", "k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["query"].startswith("SPARQL") and body["k"] == 2
    first, second = body["results"]
    assert first["id"] == "b3" and first["uri"] == "books://b3"
    assert first["similarity"] >= second["similarity"]


def test_topic_filter_and_validation(client: TestClient) -> None:
    results = client.get("/api/search", params={"q": "data", "topic": "databases"}).json()["results"]
    assert results and all("databases" in r["topics"] for r in results)
    assert client.get("/api/search", params={"q": ""}).status_code == 422
    assert client.get("/api/search", params={"q": "x", "k": 0}).status_code == 422


def test_reindex(client: TestClient) -> None:
    response = client.post("/api/reindex")
    assert response.status_code == 200
    report = response.json()
    assert report["indexed_books"] >= 17 and report["source"].startswith("file")


def test_embedder_problem_is_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> None:
        raise mcp_search_server.EmbedderMismatchError("index built with another embedder")

    monkeypatch.setattr(mcp_search_server, "search", broken)
    response = client.get("/api/search", params={"q": "rdf"})
    assert response.status_code == 503 and "another embedder" in response.json()["detail"]


@pytest.mark.no_db
def test_host_allow_list(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(mcp_search_server.build_http_app(), base_url="http://evil.example:8001") as c:
        assert c.get("/api/docs").status_code == 400
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "pgvector-search")
    with TestClient(mcp_search_server.build_http_app(), base_url="http://pgvector-search:8001") as c:
        assert c.get("/api/docs").status_code == 200
