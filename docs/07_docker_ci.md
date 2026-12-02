# Step 7 — Docker, CI and documentation

## 1. Goal

Make the project runnable and verifiable by someone else: container images for the API and
the app, a Compose file for the local stack, continuous integration on every push, and the
final documentation (README, single reproduction guide).

## 2. Configuration changes

- **Ollama host configurable:** `BI_OLLAMA_HOST` (default `http://127.0.0.1:11434`), read
  once in `src/rag/generate.py`; the latency benchmark now imports the same constant (it was
  still using `localhost`). Test: `test_ollama_host_env_override`.
- **Requirements split:** `requirements-api.txt` (direct imports of the API, measured by
  listing the distributions loaded at startup), `requirements-app.txt` (Streamlit, httpx,
  pandas), and `requirements.txt` = both + data / ML / NLP / notebook / test tools. Each
  version is pinned in one place. DuckDB pinned to 2.0.0 (the database file format must match).
  A typo (`umap-learn==0.6.0c`, read by pip as a release candidate) would have broken any
  clean install.

## 3. Images

| | `bi-api` | `bi-app` |
|---|---|---|
| Base | python:3.12-slim | python:3.12-slim |
| Content | `src/`, `api/`, PyTorch CPU, MiniLM | `app/`, `.streamlit/`, Streamlit |
| Size on disk / compressed | 3.09 GB / 715 MB | 803 MB / 184 MB |
| Runtime network | none (Hugging Face offline) | API only |

- Layer order: dependencies → model → code, so a code change rebuilds only the last layer.
- The embedding model is downloaded at build time; `HF_HUB_OFFLINE=1` at runtime.
- No data in the images: `data/processed` is mounted at runtime.
- Non-root user, health checks (`/health`, `/_stcore/health`), single uvicorn worker
  (state, profile cache and LLM slot live in one process).
- Inside containers the servers listen on `0.0.0.0` (Streamlit's `127.0.0.1` from
  `config.toml` is overridden on the command line); exposure is controlled by Compose.
- `.dockerignore` keeps data, models, venvs, `.git` and personal files out of the build
  context.

## 4. Compose

- Ollama stays on the host (models already pulled, several GB), reached at
  `host.docker.internal` (`extra_hosts: host-gateway` makes the name work on Linux too; there,
  Ollama must listen on `0.0.0.0`).
- `data/processed` mounted read-write (ChromaDB uses SQLite), `beauty.duckdb` mounted
  read-only on top of it.
- Ports published on `127.0.0.1` only: nothing is reachable from the network.
- The app waits for a healthy API; `/health` returns 200 even when degraded, so the app
  starts and shows the error when Ollama is down.

## 5. Continuous integration (GitHub Actions)

| Job | What it proves | Result |
|---|---|---|
| Unit tests | the full suite passes on a clean Ubuntu machine with Python 3.12, without data or models | 152 passed, 15 skipped |
| Docker | `docker-compose.yml` is valid, both images build, API / RAG / priority tests pass inside the API image | 75 passed |

**Not covered by CI:** running with the real data (not on GitHub), the connection from a
container to Ollama on the host, and ChromaDB performance on a mounted volume.

## 6. Local Docker: not possible

Docker Desktop not starting

## 7. Documentation

- `README.md`: problem, architecture diagram (Mermaid), data decisions, results (classifier,
  RAG evaluation and blind-paired manual rating, priority score), screenshots, how to run
  (local, Docker), tests and CI, design choices, limitations.
- `docs/reproduce.md`: every command from the raw Kaggle files to the running app, in
  dependency order; the single source of truth. Step reports are snapshots.

## 8. Reproduce

```bash
docker compose config --quiet                     # validate the Compose file
docker build -f docker/api.Dockerfile -t bi-api .
docker build -f docker/app.Dockerfile -t bi-app .
docker compose up --build                         # needs data/processed and Ollama on the host
```