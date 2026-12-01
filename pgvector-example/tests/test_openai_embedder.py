"""OpenAI embeddings without calling OpenAI: a fake client with the SDK's response shape."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import embeddings
import ingest
import search
from catalog import read_books_file
from embeddings import HashingEmbedder, OpenAIEmbedder, get_embedder


class FakeOpenAI:
    """Mimics ``client.embeddings.create``: records requests, returns unnormalised vectors."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.embeddings = self
        self._lexical = HashingEmbedder()   # deterministic stand-in for the real model

    def create(self, model: str, input: list[str], dimensions: int) -> SimpleNamespace:  # noqa: A002
        self.requests.append({"model": model, "input": input, "dimensions": dimensions})
        vectors = [3.0 * v for v in self._lexical.embed(input)]          # not unit length
        data = [SimpleNamespace(index=i, embedding=v.tolist()) for i, v in enumerate(vectors)]
        return SimpleNamespace(data=list(reversed(data)))                # out of order


@pytest.mark.no_db
def test_requests_384_dims_in_batches_and_normalises() -> None:
    fake = FakeOpenAI()
    embedder = OpenAIEmbedder(client=fake, batch_size=2)
    vectors = embedder.embed(["linked data", "sparql queries", "service workers"])
    assert [len(r["input"]) for r in fake.requests] == [2, 1]          # batched
    assert {(r["model"], r["dimensions"]) for r in fake.requests} == {("text-embedding-3-small", 384)}
    assert embedder.name == "openai/text-embedding-3-small"
    assert all(abs(float(np.linalg.norm(v)) - 1) < 1e-5 for v in vectors)
    expected_first = HashingEmbedder().embed(["linked data"])[0]       # order restored by .index
    assert np.allclose(vectors[0], expected_first, atol=1e-6)


@pytest.mark.no_db
@pytest.mark.parametrize("value", [None, "", "  ", "sk-..."])   # unset, empty (Docker), blank, placeholder
def test_missing_key_gives_clear_error(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", value)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIEmbedder()


@pytest.mark.no_db
def test_embedder_is_built_once_per_process() -> None:
    assert get_embedder("hashing") is get_embedder("hashing")


def test_index_and_search_with_openai_and_mismatch_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_embedder = OpenAIEmbedder(client=FakeOpenAI())
    pick = {"openai": fake_embedder, "hashing": embeddings.HashingEmbedder()}
    monkeypatch.setattr(ingest, "get_embedder", lambda name=None: pick[name or "openai"])
    monkeypatch.setattr(search, "get_embedder", lambda name=None: pick[name or "openai"])

    ingest.index_books(read_books_file())                                # embeddings "from OpenAI"
    hits = search.search("SPARQL query language for RDF graphs", k=1)
    assert hits[0].id == "b3"

    with pytest.raises(search.EmbedderMismatchError, match="openai/text-embedding-3-small"):
        search.search("rdf", embedder_name="hashing")                   # wrong space: refused


@pytest.mark.anyio
async def test_mismatch_reaches_the_mcp_client_as_a_readable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp import Client

    import mcp_search_server

    monkeypatch.setattr(search, "get_embedder", lambda name=None: OpenAIEmbedder(client=FakeOpenAI()))
    async with Client(mcp_search_server.mcp) as client:        # index was built with "hashing"
        result = await client.call_tool("semantic_search", {"query": "rdf"})
    assert result.is_error and "index was built with 'hashing'" in result.content[0].text


@pytest.mark.no_db
def test_certificate_failure_points_to_certs_readme() -> None:
    import ssl

    class InterceptedOpenAI(FakeOpenAI):
        def create(self, **kwargs: Any) -> SimpleNamespace:
            try:
                raise ssl.SSLCertVerificationError(
                    "[SSL: CERTIFICATE_VERIFY_FAILED] self-signed certificate in certificate chain")
            except ssl.SSLError as tls:
                raise ConnectionError("Connection error.") from tls    # like openai.APIConnectionError

    with pytest.raises(RuntimeError, match="certs/README.md"):
        OpenAIEmbedder(client=InterceptedOpenAI()).embed(["rdf"])
