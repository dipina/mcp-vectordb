"""REST → MCP → pgvector, end to end, without starting any HTTP server.

The MCP server runs in-memory (``Client(server_object)``) and the REST app runs in
FastAPI's TestClient. Skipped when the database is not reachable.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import mcp_search_server
import rest_api


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """REST client whose MCP calls go to the in-memory server instead of HTTP."""
    real = rest_api.call_semantic_search

    async def in_memory(query: str, k: int, topic: str | None, server: object = None) -> list:
        return await real(query, k, topic, server=mcp_search_server.mcp)

    monkeypatch.setattr(rest_api, "call_semantic_search", in_memory)
    return TestClient(rest_api.app)


def test_search_returns_ranked_books(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": "SPARQL query language for RDF", "k": 2})
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    assert results[0]["title"] == "Learning SPARQL" and results[0]["uri"] == "books://b3"
    assert results[0]["similarity"] >= results[1]["similarity"]


def test_topic_filter(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": "data", "topic": "databases"})
    assert all("databases" in r["topics"] for r in response.json()["results"])


def test_validation_and_index(client: TestClient) -> None:
    assert client.get("/api/search", params={"q": ""}).status_code == 422
    assert "<form" in client.get("/").text


def test_unreachable_mcp_server_gives_502(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rest_api, "MCP_SERVER_URL", "http://127.0.0.1:9/mcp")
    response = TestClient(rest_api.app).get("/api/search", params={"q": "rdf"})
    assert response.status_code == 502
