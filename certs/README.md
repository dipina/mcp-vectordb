# Extra root certificates for the containers

Put here the root certificate(s) of a network that **re-signs HTTPS traffic**: a university or corporate proxy (Zscaler, Fortinet, Palo Alto, Netskope…) or an antivirus with "HTTPS scanning". Docker Compose mounts this folder at `/certs` in every container that calls OpenAI (`ingest`, `pgvector-search`, `cli`, `agent`). At startup, the Python code adds each `*.crt`, `*.pem` or `*.cer` file (PEM or binary DER) to the system's trusted certificates.

The rest of this file covers when you need it, how to get the certificate, and how to verify it.

## When you need this

The containers fail with:

```
httpcore2.ConnectError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed:
self-signed certificate in certificate chain
openai.APIConnectionError: Connection error.
```

Your browser and Python on Windows still work. They trust the Windows certificate store, where IT installed the proxy's root certificate. A Linux container only knows the public root certificates, so it rejects the re-signed certificate.

If you are *not* on such a network, leave this folder empty: nothing changes.

## Getting the certificate

**Windows** (from the repository root):

```powershell
powershell -ExecutionPolicy Bypass -File certs\export-windows.ps1
```

The script connects to `api.openai.com`, lets Windows build the certificate chain, and saves every certificate above the server's own to `certs\network-ca.crt`. It also prints their names. A name such as *Zscaler Root CA*, *Fortinet…*, *Universidad…* or your antivirus's means interception is happening. If the names are only public authorities (DigiCert, Google Trust Services, Let's Encrypt…), Windows sees no interception, and the problem is elsewhere (for example Docker Desktop's own proxy settings).

**By hand, from the browser:** open `https://api.openai.com` and click the padlock → *Connection is secure* → *Certificate*. Select the **top** certificate in *Certification path* / *Details*, then **Export** as *Base-64 (.cer/.crt)* and save it in this folder.

**macOS:** in *Keychain Access* → *System Roots* or *System*, find the proxy's root (as named by your IT), then *File → Export Items…* as `.pem`. Or use `security find-certificate -a -p -c "<name>" > certs/network-ca.crt`.

**Linux:** your IT usually installed it in `/usr/local/share/ca-certificates/`; copy that `.crt` here.

**Or ask your IT department** for the "HTTPS inspection root certificate".

## Use it and verify

No rebuild is needed. Compose notices the configuration change and recreates the containers:

```powershell
docker compose up -d
docker compose logs ingest
#   [certs] trusting 1 extra CA certificate(s) from /certs
#   Indexed 17 books from MCP resource catalog://books at http://book-catalog:8000/mcp with 'openai/text-embedding-3-small' in …s
```

If it still fails, the file probably doesn't contain the **root** of the chain the container sees. Export the whole chain (the script does this), or ask IT for the root certificate.

## Notes

- **Security:** only add certificates your organization actually installed on your machine. This adds trust; it never turns certificate checking off. Don't "fix" the error with `verify=False`: that would accept anyone in the middle.
- The certificate files are ignored by git (see `.gitignore`), because they belong to your network, not to the project.
- **Python directly on Windows or macOS** doesn't need this: the OpenAI SDK's HTTP client uses the operating system's trust store there. On Linux it reads `/etc/ssl/certs`, or the file named by `SSL_CERT_FILE`, which is what this mechanism sets.
- **Image builds behind the same proxy:** if `docker compose build` itself fails during `pip install` with the same SSL error, build on another network once (the image is then cached), or configure the proxy in Docker Desktop (*Settings → Resources → Proxies*).
