"""Load the ``.env`` files into the environment.

Precedence (first wins): real environment variables, then ``pgvector-example/.env``
(local overrides, e.g. ``DATABASE_URL``), then the repository root ``.env`` (shared
settings such as ``OPENAI_API_KEY``, also read by the agent and by docker compose).
Imported for its side effect by ``db.py`` and ``embeddings.py``. It also adds extra
root certificates (``EXTRA_CA_CERTS_DIR``) for networks that re-sign HTTPS traffic.
"""

from __future__ import annotations

import os
import ssl
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_FILES = (HERE / ".env", HERE.parent / ".env")  # folder first, then repository root


def load_dotenv(path: Path) -> None:
    """Set KEY=VALUE pairs from ``path`` that are not already in the environment.

    Args:
        path: File to read if present (inline ``# comments`` are ignored).
    """
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split(" #", 1)[0].strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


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


for env_file in ENV_FILES:
    load_dotenv(env_file)
use_extra_ca_certs()
