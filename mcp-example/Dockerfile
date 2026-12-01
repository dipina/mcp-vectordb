# Book Catalog MCP server image.
# Default command speaks stdio (what the Docker MCP Toolkit/Gateway expects);
# docker-compose.yml overrides it to serve Streamable HTTP + REST API + web client on port 8000.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MCP_HOST=0.0.0.0 MCP_PORT=8000
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py web.py catalog_rest.py books.json ./
COPY webclient ./webclient
RUN useradd --create-home mcp && chown -R mcp /app
USER mcp

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 0
ENTRYPOINT ["python", "server.py"]
CMD ["--transport", "stdio"]
