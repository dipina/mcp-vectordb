"""Embedding back-ends: a local model, the OpenAI API, and an offline hashing fallback.

All three produce L2-normalised 384-dimensional vectors, so they fit the same
``vector(384)`` column. Choose one with the ``EMBEDDER`` environment variable:

* ``openai`` (default) - semantic embeddings from the OpenAI API
  (``text-embedding-3-small`` by default), asked for 384 dimensions. Needs
  ``OPENAI_API_KEY`` (the same key the agent's LLM uses); no PyTorch. The book texts
  and every search query are sent to OpenAI.
* ``sentence-transformers`` - local model ``all-MiniLM-L6-v2``, downloaded from
  Hugging Face on first use (~90 MB), runs on CPU with PyTorch. No key, nothing leaves
  your machine. Install it with ``pip install -r requirements-local-model.txt``.
* ``hashing`` - no download, no ML: hashes words into buckets. It only captures
  word overlap (lexical similarity), but it is deterministic and good for tests.

The three vector spaces are unrelated: always search with the embedder you indexed with.
"""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from typing import Any, Protocol

import numpy as np

import settings  # noqa: F401 - loads .env (e.g. EMBEDDER, OPENAI_API_KEY)

DIMENSIONS: int = 384


class Embedder(Protocol):
    """Anything that turns texts into fixed-size vectors."""

    name: str
    dimensions: int

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Embed a batch of texts.

        Args:
            texts: Input strings.

        Returns:
            One float32 vector of length ``dimensions`` per input text.
        """
        ...


class SentenceTransformerEmbedder:
    """Semantic embeddings with a small open-weight model (no API key needed)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        """Load the model.

        Args:
            model_name: Any sentence-transformers model with 384 output dimensions.

        Raises:
            RuntimeError: If sentence-transformers (and PyTorch) are not installed.
            ValueError: If the model's dimensionality does not match the table.
        """
        try:
            from sentence_transformers import SentenceTransformer  # heavy import, done lazily
        except ImportError as exc:
            raise RuntimeError("EMBEDDER=sentence-transformers needs the local model: "
                               "pip install -r pgvector-example/requirements-local-model.txt") from exc

        self.model = SentenceTransformer(model_name)
        self.name = model_name
        # v6 renamed get_sentence_embedding_dimension -> get_embedding_dimension
        get_dim = getattr(self.model, "get_embedding_dimension", None) or \
            self.model.get_sentence_embedding_dimension
        self.dimensions = get_dim()
        if self.dimensions != DIMENSIONS:
            raise ValueError(f"{model_name} has {self.dimensions} dims; table expects {DIMENSIONS}")

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Embed texts with cosine-ready (normalised) vectors.

        Args:
            texts: Input strings.

        Returns:
            Normalised float32 vectors.
        """
        vectors = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return [v.astype(np.float32) for v in vectors]


class OpenAIEmbedder:
    """Semantic embeddings from the OpenAI API, shortened to the table's 384 dimensions.

    ``text-embedding-3-*`` models are trained so that their vectors can be cut down
    (the API's ``dimensions`` parameter) while keeping most of their quality. That lets
    them share the ``vector(384)`` column with the local model. Older models such as
    ``text-embedding-ada-002`` do not support ``dimensions``.
    """

    def __init__(self, model: str | None = None, client: Any = None, batch_size: int = 256) -> None:
        """Create the API client.

        Args:
            model: Embedding model; defaults to ``$OPENAI_EMBEDDING_MODEL`` or
                ``text-embedding-3-small``.
            client: An ``openai.OpenAI``-compatible client (tests pass a fake).
            batch_size: Texts per API request.

        Raises:
            RuntimeError: If no client is given and ``OPENAI_API_KEY`` is not set.
        """
        model = model or os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.name = f"openai/{model}"
        self.model = model
        self.dimensions = DIMENSIONS
        self.batch_size = batch_size
        if client is None:
            # Unset, empty (Docker passes "" when Compose finds no key) or the .env.example placeholder.
            if os.environ.get("OPENAI_API_KEY", "").strip() in {"", "sk-..."}:
                raise RuntimeError("EMBEDDER=openai needs OPENAI_API_KEY: copy .env.example to .env at the "
                                   "repository root and set it (https://platform.openai.com/api-keys), "
                                   "or use EMBEDDER=sentence-transformers for the local model. In Docker, "
                                   "start compose from the folder that contains that .env.")
            from openai import OpenAI  # reads OPENAI_API_KEY (and OPENAI_BASE_URL, if set)

            client = OpenAI()
        self.client = client

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Embed texts with one API request per batch.

        Args:
            texts: Input strings.

        Returns:
            Normalised float32 vectors, in input order.
        """
        out: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            try:
                response = self.client.embeddings.create(
                    model=self.model, input=texts[start:start + self.batch_size], dimensions=self.dimensions)
            except Exception as exc:
                if _certificate_error(exc):
                    raise RuntimeError(
                        "Cannot verify OpenAI's HTTPS certificate (CERTIFICATE_VERIFY_FAILED): your network "
                        "probably re-signs HTTPS (proxy or antivirus). Put its root certificate in the "
                        "repository's certs/ folder and restart: see certs/README.md.") from exc
                raise
            for item in sorted(response.data, key=lambda d: d.index):
                vec = np.asarray(item.embedding, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                out.append(vec / norm if norm else vec)  # API vectors are already unit length
        return out


def _certificate_error(exc: BaseException) -> bool:
    """Whether an exception (or its causes) is a TLS certificate verification failure.

    Args:
        exc: The exception raised by the OpenAI client.

    Returns:
        True for CERTIFICATE_VERIFY_FAILED anywhere in the cause chain.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if "CERTIFICATE_VERIFY_FAILED" in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


class HashingEmbedder:
    """Deterministic bag-of-words embedder (feature hashing), for offline use."""

    name = "hashing"
    dimensions = DIMENSIONS
    _token = re.compile(r"[a-z0-9áéíóúñü]+")
    _stopwords = frozenset(
        "a an and are as at be by do does for from how i in into is it its of on or so "
        "such that the their them they this to up use uses using what when which with".split()
    )

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Hash word unigrams and bigrams into signed buckets.

        Args:
            texts: Input strings.

        Returns:
            Normalised float32 vectors.
        """
        out: list[np.ndarray] = []
        for text in texts:
            words = [w for w in self._token.findall(text.lower()) if w not in self._stopwords]
            features = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
            vec = np.zeros(self.dimensions, dtype=np.float32)
            for feature in features:
                digest = hashlib.md5(feature.encode()).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                vec[index] += 1.0 if digest[4] % 2 == 0 else -1.0
            norm = float(np.linalg.norm(vec))
            out.append(vec / norm if norm else vec)
        return out


def get_embedder(name: str | None = None) -> Embedder:
    """Return the embedder selected by name or by the ``EMBEDDER`` env variable.

    The instance is cached per process, so the local model is loaded (or the API
    client created) once, not on every search.

    Args:
        name: ``"openai"``, ``"sentence-transformers"`` or ``"hashing"``; ``None`` reads
            ``EMBEDDER`` (default ``openai``).

    Returns:
        A ready-to-use embedder.

    Raises:
        ValueError: For an unknown embedder name.
    """
    return _build_embedder((name or os.environ.get("EMBEDDER", "openai")).lower())


@lru_cache(maxsize=None)
def _build_embedder(choice: str) -> Embedder:
    """Create an embedder once per name (see ``get_embedder``)."""
    if choice in {"sentence-transformers", "st", "minilm"}:
        return SentenceTransformerEmbedder()
    if choice == "openai":
        return OpenAIEmbedder()
    if choice == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown embedder '{choice}' (use sentence-transformers, openai or hashing)")
