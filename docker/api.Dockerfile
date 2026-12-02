# API image: FastAPI + RAG (MiniLM embeddings, ChromaDB, DuckDB). CPU only.
# Build from the repo root:  docker build -f docker/api.Dockerfile -t bi-api .
# Data is NOT baked in: mount data/processed at /app/data/processed at runtime.
FROM python:3.12-slim

ARG EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    ANONYMIZED_TELEMETRY=False

RUN useradd --create-home --uid 1000 bi
WORKDIR /app

# 1. Dependencies (cached layer; torch comes from the CPU wheel index declared in the file)
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# 2. Embedding model baked into the image: the container never calls the Hugging Face Hub
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBED_MODEL}')" \
    && chown -R bi:bi /opt/hf

ENV HF_HUB_OFFLINE=1 \
    BI_OLLAMA_HOST=http://host.docker.internal:11434

# 3. Code last (changes most often)
COPY src/ src/
COPY api/ api/

USER bi
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# Single worker by design: app state, profile cache and LLM semaphore live in one process
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]