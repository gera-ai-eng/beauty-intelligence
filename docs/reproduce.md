# Reproduce the project

Source of truth for commands, from the raw Kaggle files to the running app.
Step reports (`docs/01_data.md` … `docs/07_docker_ci.md`) are snapshots taken
at the end of each step; when they disagree with this file, this file wins.

All commands run **from the repository root**. Timings were measured on a laptop CPU
(8 threads, no GPU). Commands are shown for PowerShell.

## 0. Setup

**Requirements:** Python 3.12, ~15 GB of free disk space (data, embeddings, index, models),
[Ollama](https://ollama.com) for the LLM part.

```powershell
python -m venv venv_bi312
.\venv_bi312\Scripts\Activate.ps1
python -m pip install -r requirements.txt  # full dev environment
```

**Data:** download the Kaggle dataset *Sephora Products and Skincare Reviews*
(https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) and put
`product_info.csv` and the five `reviews_*.csv` files in `data/raw/`. The data is not
redistributed in this repository.

**LLMs (step 4 onwards):**

```powershell
ollama pull qwen2.5:7b      # default model of the API
ollama pull llama3.2:3b     # fast option
```

## 1. Data pipeline (~15 s)

```powershell
python -m src.data.ingest    # CSV -> raw tables (all VARCHAR) in data/processed/beauty.duckdb
python -m src.data.clean     # runs sql/01..06 in order: staging, clean, split, ML sample, canonical reviews
```

## 2. Baseline (~1 min)

```powershell
python -m src.ml.train_baseline   # TF-IDF + logistic regression, selection on val -> models/, reports/baseline_selection.json
python -m src.ml.evaluate         # one-shot test evaluation -> reports/baseline_test.json
```

## 3. Transformer, embeddings, topics, lexicon (~2 h in total)

```powershell
python -m src.nlp.train_transformer      # DistilBERT fine-tuning, ~80 min (smoke test: --limit 400 --epochs 1)
python -m src.nlp.evaluate_transformer   # threshold on val + test once (~8 min)
python -m src.nlp.compare_models         # paired bootstrap + error sets (< 1 min)
python -m src.nlp.embeddings             # MiniLM embeddings of all negatives (~20 min, cached)
python -m src.nlp.topics                 # BERTopic on negatives (~6 min)
python -m src.nlp.lexicon_eval           # dissatisfaction lexicon v1 vs v2 (~10 min)
```

## 4. RAG index and evaluation

```powershell
python -m src.rag.index                  # Chroma index, 236,624 reviews (~30 min; needs step 3 embeddings + topics)
python -m src.rag.validate_questions     # checks eval/rag_questions.jsonl against the data
python -m src.rag.evaluate_rag           # retrieval + answers for both models (~40 min, resumable from eval/runs/)
python -m src.rag.rating_sheet           # builds eval/runs/manual_rating.csv for manual rating
python -m src.rag.rating_sheet --score   # after rating: -> reports/rag_manual_rating.json
```

Optional: `python -m src.rag.bench_llm` (Ollama CPU latency benchmark -> `reports/llm_latency.json`).

## 5. Priority score (~7 min)

Stop the API first: it would hold a lock on the DuckDB file.

```powershell
python -m src.priority.factors_table     # review_factors table (~7 min)
python -m src.priority.score             # priority_scores table + reports/priority_summary.json (~3 s)
```

## 6. Run the app (local)

Ollama must be running. Use `127.0.0.1`, not `localhost`, on Windows (see README).

```powershell
# terminal 1 - API (docs at http://127.0.0.1:8000/docs)
uvicorn api.main:app --port 8000 --no-access-log

# terminal 2 - Streamlit app (http://127.0.0.1:8501)
streamlit run app/Home.py
```

Environment variables: `BI_OLLAMA_HOST` (default `http://127.0.0.1:11434`), `BI_API_URL`
(app -> API, default `http://127.0.0.1:8000`), `BI_PREWARM=0` (disables the category
profile prewarm at API startup).

To run with Docker instead, see the README (`docker compose up --build`).

## 7. Tests

```powershell
python -m pytest -q
```

167 tests. Without `data/` and `models/` (as in CI), the 15 tests that need the built
database or the trained baseline are skipped automatically: 152 pass.