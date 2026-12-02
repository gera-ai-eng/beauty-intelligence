# App image: Streamlit UI. Talks to the API over HTTP only (no src/, no torch).
# Build from the repo root:  docker build -f docker/app.Dockerfile -t bi-app .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    BI_API_URL=http://api:8000

RUN useradd --create-home --uid 1000 bi
WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY .streamlit/ .streamlit/
COPY app/ app/

USER bi
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"

# --server.address overrides .streamlit/config.toml (127.0.0.1 locally, all interfaces in a container)
CMD ["streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]