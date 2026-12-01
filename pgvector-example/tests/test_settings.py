"""The shared .env: folder file first, then the repository root; real env variables win."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import settings


@pytest.mark.no_db
def test_env_files_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "folder.env").write_text("EMBEDDER=hashing\n")
    (tmp_path / "root.env").write_text(
        "EMBEDDER=openai\nOPENAI_API_KEY=sk-from-root  # shared key\nOPENAI_MODEL=gpt-x\n")
    monkeypatch.delenv("EMBEDDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "from-shell")
    for path in (tmp_path / "folder.env", tmp_path / "root.env"):    # same order as settings.ENV_FILES
        settings.load_dotenv(path)
    assert os.environ["EMBEDDER"] == "hashing"              # folder .env overrides the root .env
    assert os.environ["OPENAI_API_KEY"] == "sk-from-root"   # shared key from the root .env
    assert os.environ["OPENAI_MODEL"] == "from-shell"       # the shell beats both files


@pytest.mark.no_db
def test_root_env_is_the_repository_root() -> None:
    assert settings.ENV_FILES[1] == Path(settings.__file__).resolve().parents[1] / ".env"


def _a_ca_certificate_pem() -> str:
    """First certificate of certifi's bundle, as a stand-in for a proxy root CA."""
    import certifi

    text = Path(certifi.where()).read_text()
    start = text.index("-----BEGIN CERTIFICATE-----")
    return text[start:text.index("-----END CERTIFICATE-----", start) + len("-----END CERTIFICATE-----")] + "\n"


@pytest.mark.no_db
def test_extra_ca_certs_bundle_adds_pem_and_der(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ssl

    pem = _a_ca_certificate_pem()
    certs = tmp_path / "certs"
    certs.mkdir()
    (certs / "network-ca.crt").write_text("# Ñandú Proxy Root CA\n" + pem)        # PEM with a comment
    (certs / "exported.cer").write_bytes(ssl.PEM_cert_to_DER_cert(pem))       # binary, as from Windows
    (certs / "README.md").write_text("ignored")
    base = tmp_path / "base.pem"
    base.write_text(pem)
    monkeypatch.setenv("EXTRA_CA_CERTS_DIR", str(certs))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)

    bundle = settings.use_extra_ca_certs(base_bundle=str(base))

    assert bundle and os.environ["SSL_CERT_FILE"] == bundle
    assert Path(bundle).read_text().count("BEGIN CERTIFICATE") == 3          # base + 2 extras
    ssl.create_default_context(cafile=bundle)                                # loads as a CA file


@pytest.mark.no_db
def test_extra_ca_certs_is_a_no_op_without_files_or_when_already_set(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXTRA_CA_CERTS_DIR", str(tmp_path))                  # empty folder
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    assert settings.use_extra_ca_certs() is None and "SSL_CERT_FILE" not in os.environ
    (tmp_path / "x.crt").write_text(_a_ca_certificate_pem())
    monkeypatch.setenv("SSL_CERT_FILE", "/explicit/choice.pem")              # user's own setting wins
    assert settings.use_extra_ca_certs() is None
    monkeypatch.delenv("EXTRA_CA_CERTS_DIR")                                 # not in Docker: never runs
    monkeypatch.delenv("SSL_CERT_FILE")
    assert settings.use_extra_ca_certs() is None
