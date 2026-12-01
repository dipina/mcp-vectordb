# Python side of the pgvector example: ingest.py, search.py, mcp_search_server.py and rest_api.py.
#
#   docker build -t pgvector-example-app .                                # OpenAI API embeddings (~200 MB, needs OPENAI_API_KEY)
#   docker build -t pgvector-example-app --build-arg EMBEDDER=sentence-transformers .   # local model (~1 GB, no key)
#   docker build -t pgvector-example-app --build-arg EMBEDDER=hashing .   # offline hashing embedder (~200 MB)
#
# Normally you don't build it by hand: `docker compose --profile app up` does it.
FROM python:3.13-slim

# openai (API, no PyTorch) | sentence-transformers (local model, PyTorch) | hashing (no model, no PyTorch)
ARG EMBEDDER=openai
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EMBEDDER=${EMBEDDER} \
    HF_HOME=/opt/hf-cache \
    DATABASE_URL=postgresql://rag:rag@db:5432/rag \
    BOOKS_FILE=/app/books.json
WORKDIR /app

COPY requirements.txt requirements-local-model.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Local model only: CPU-only PyTorch (much smaller than the default CUDA build) + sentence-transformers.
RUN if [ "$EMBEDDER" = "sentence-transformers" ]; then \
        pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
        pip install --no-cache-dir -r requirements-local-model.txt; \
    fi

# Download the embedding model at build time, so containers start fast and work offline.
RUN if [ "$EMBEDDER" = "sentence-transformers" ]; then \
        python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"; \
    fi

COPY *.py ./
COPY web ./web
COPY db ./db
RUN useradd --create-home app && mkdir -p /opt/hf-cache && chown -R app /app /opt/hf-cache
USER app

EXPOSE 8001 8002
# `docker compose run --rm cli search.py "question"` runs any script.
ENTRYPOINT ["python"]
CMD ["search.py", "--help"]
