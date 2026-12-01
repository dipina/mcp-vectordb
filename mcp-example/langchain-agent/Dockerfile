# LangChain / LangGraph agent that drives the Book Catalog MCP server with an OpenAI model.
# Normally started from the repository root:
#   OPENAI_API_KEY=sk-... docker compose run --rm agent agent_langchain.py "Books about RDF?"
#   OPENAI_API_KEY=sk-... docker compose run --rm agent agent_langgraph.py     # interactive chat
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MCP_TRANSPORT=http MCP_URL=http://book-catalog:8000/mcp
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./
RUN useradd --create-home agent && chown -R agent /app
USER agent

ENTRYPOINT ["python"]
CMD ["agent_langchain.py"]
