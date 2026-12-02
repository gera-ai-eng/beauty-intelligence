# Beauty Intelligence — AI for Product & Consumer Insights

[![CI](https://github.com/gera-ai-eng/beauty-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/gera-ai-eng/beauty-intelligence/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

**What do customers actually complain about, and which product issues should be fixed first?**
This project turns 1.09 million Sephora skincare reviews (2,351 products) into answers a
product team can act on: a negative-review classifier, a lexicon of dissatisfaction factors,
a heuristic priority score per product / brand / category, and a local RAG assistant that
answers questions with citations to real reviews.

End to end, on a laptop CPU, with free tools only and nothing leaving the machine:
data pipeline (DuckDB / SQL) → ML baseline → fine-tuned Transformer → topics → RAG with a
local LLM (Ollama) → FastAPI → Streamlit → Docker + CI.

**Highlights**

- **Classifier:** fine-tuned DistilBERT reaches PR-AUC **0.960** and F1 **0.906** on a held-out
  test set of unseen products, vs 0.952 / 0.894 for TF-IDF + logistic regression: a small but
  significant gain (paired product-level bootstrap), for ~60x the training cost.
- **RAG assistant:** answers grounded in retrieved reviews, every bullet cited (0 invalid
  citations on a 42-question evaluation set), refusal when the evidence is not there,
  evaluated with automatic checks **and** a blind-paired manual rating of two local LLMs.
- **Priority score:** ranks issues by rate × frequency × severity × rating impact; for example,
  it surfaces reformulation complaints on specific products (102 of 146 negative reviews for
  the top-ranked product) that a global view would hide.

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline pipeline (python -m src.*)"]
        RAW["Kaggle CSVs<br/>1.09M reviews"] --> DB[("DuckDB<br/>SQL 01-06: clean, split,<br/>sample, canonical")]
        DB --> CLF["Classifiers<br/>TF-IDF + LR · DistilBERT"]
        DB --> LEX["Lexicon v2<br/>17 dissatisfaction factors"]
        DB --> EMB["MiniLM embeddings"]
        EMB --> TOP["BERTopic<br/>87 topics"]
        LEX --> PRIO[("priority_scores<br/>global · category ·<br/>brand · product")]
        EMB --> CHROMA[("ChromaDB<br/>236k reviews +<br/>factor / topic metadata")]
        LEX --> CHROMA
        TOP --> CHROMA
        PRIO -.-> DB
    end

    subgraph serving["Serving (local or Docker Compose)"]
        API["FastAPI<br/>catalog · search · profile ·<br/>ask (streaming) · priority"]
        APP["Streamlit app<br/>Ask · Priorities ·<br/>Profile · Search"]
        LLM["Ollama on the host<br/>qwen2.5:7b · llama3.2:3b"]
        APP -->|HTTP| API
        API -->|"prompt with cited context"| LLM
    end

    DB -->|read-only at startup| API
    CHROMA -->|retrieval| API
```

The app depends on the API only (no shared code), so each side runs in its own container.
The API loads the catalog and the priority table into memory once at startup, so no DuckDB
lock is held while it runs. It serves retrieval itself and allows a single LLM generation at a
time (CPU), streamed to the UI.

## Data and pipeline

[Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
(Kaggle, not redistributed here): **1,092,411 reviews** of **2,351 skincare products** by 502,564 authors, 2008–2023
(84% from 2018 onwards). A review is *negative* when rated 1–2 stars: 10.4% of reviews.

The pipeline is a sequence of numbered SQL files (`sql/01..06`) run in DuckDB by
`src/data/clean.py`: raw (all text) → typed staging → clean table (99.82% of reviews kept) →
split → modelling sample → canonical reviews. It runs in ~15 s.

Data decisions that change the results:

- **Split by product, not by review** (70 / 15 / 15): the test set contains only products the
  models never saw, so the scores measure generalisation to new products.
- **Syndicated duplicates.** Sephora displays the same review under several variants of a
  product (full size, mini, refill, set): 122,419 copies, up to 19 per review. Product-level
  views keep them (that is what customers see); every cross-product aggregate (brand,
  category, global) uses **canonical reviews only** (969,992), so a review counts once.
  A leakage check showed that 1.26% of test reviews have an identical text in the training
  sample; removing them lowers both models slightly and does not change the comparison.
- **No target leakage:** `is_recommended` is excluded from features, models use the review
  text only (title + body).
- **Modelling sample:** 70,000 training reviews rebalanced to 30% negatives; validation and
  test (15,000 each) keep the natural rate (11.2% / 9.8%). 3-star reviews and reviews under
  5 words are excluded from the binary task only.

## Results

### Negative-review classifier (test set, 15,000 reviews from 311 unseen products, evaluated once)

| Model | PR-AUC [95% CI] | Precision | Recall | F1 [95% CI] | Train / infer 15k (CPU) |
|---|---|---|---|---|---|
| Majority baseline | 0.098 | – | – | – | – |
| TF-IDF (1–2 grams) + logistic regression | 0.952 [0.939–0.961] | 0.880 | 0.909 | 0.894 [0.880–0.906] | ~1 min / < 1 s |
| DistilBERT, fine-tuned (15k training subset) | **0.960** [0.949–0.970] | 0.908 | 0.905 | **0.906** [0.891–0.920] | ~63 min / 8.2 min |

Confidence intervals come from a product-level bootstrap; model selection and decision
thresholds were tuned on validation only. The paired bootstrap difference is small but
significant (ΔPR-AUC +0.009 [0.001, 0.018], ΔF1 +0.012 [0.001, 0.024]). DistilBERT's tuned
threshold (0.972) is saturated, so its probabilities need calibration before being used as
scores.

### Dissatisfaction factors

A negation-aware regex lexicon (17 factors: no effect, skin reaction, hype, value,
texture, scent, packaging, reformulation, ...) tags 81.4% of negative reviews with at least
one cause. A factor is a *topic mention*, not a complaint: 42% of positive reviews mention
one too, so every downstream use compares negatives with positives. BERTopic (87 topics on
all negatives) was used to find gaps in the lexicon, not as a scoring input.

### RAG assistant (42-question evaluation set, two local LLMs)

The set contains 17 specific questions, 14 aggregate ones, 8 unanswerable (off-topic or
absent from the data) and 3 traps. It was written before tuning and never used for
development.

**Retrieval** (specific questions, k = 8): hit@3 1.00, precision@8 0.669 against a base rate
of 0.298 (×2.25), MRR 0.902.

| Automatic checks | qwen2.5:7b (default) | llama3.2:3b |
|---|---|---|
| Correct routing (search vs profile) | 0.952 | 0.952 |
| Unanswerable questions refused | 7/8 | 5/8 (8/8 incl. hedged) |
| Answerable questions wrongly refused | 5/34 | 0/34 |
| Invalid citations | 0 | 0 |
| Uncited bullets | 1.1% | 9.8% |
| Median latency, search / profile | 26 s / 52 s | 20 s / 31 s |

| Blind-paired manual rating (18 questions × 2 models) | qwen2.5:7b | llama3.2:3b |
|---|---|---|
| Correct behaviour (answer / refuse) | 16/18 | 16/18 |
| Faithfulness to cited reviews (0–2) | 1.08 | 0.81 |
| Fully faithful answers | 33% | 17% |
| Answers with ≥ 1 unsupported claim | 25% | 33% |
| Completeness (0–2) | 1.75 | 1.62 |

The manual rating corrected several automatic metrics (end-of-answer refusals, correct
"not in the data" answers penalised by regex checks) and decided the default model.
Faithfulness is the main weakness: the dominant error is a **correct theme with the wrong
citation**, and both models turned customer anecdotes into a store policy on one question.
Citation verification is the first improvement to test.

### Priority score

```text
score = max(wilson_lower(k_neg / n_neg) − share_pos, 0)   # excess rate vs positives, conservative
        × ln(1 + k_neg)                                  # frequency, diminishing returns
        × severity                                       # P(1★ | negative, factor) / P(1★ | negative)
        × max(impact, 0)                                 # rating drop when the factor is present (shrunk)
```

A heuristic ranking, documented as such, computed for 42,619 (scope, factor) pairs at the
global, category, brand and product levels (canonical reviews above product level).

- **Globally**, *no effect* dominates (25.4% of negatives vs 1.5% of positives) and tops 11
  of 12 scored categories.
- **Scent scores 0** although 20% of negatives mention it: positives mention it even more
  (21.8%). Raw counts alone would have ranked it among the top issues.
- **At product level**, the score surfaces specific issues: reformulation complaints on
  LANEIGE Water Bank Blue Hyaluronic Cream (102 of its 146 negative reviews), colour or finish
  on tinted products, underfilled packaging, a defective applicator. A *specific* view (rate
  ≥ 2× the category's) lists 29 products with reformulation issues.


## Screenshots

| Ask: streamed answer with citations | Priorities: issues ranked by score |
|---|---|
| ![Ask page](docs/images/ask.png) | ![Priorities page](docs/images/priorities.png) |

## How to run

Building the data, embeddings and index from the raw Kaggle files takes a few hours on a CPU:
every command is in **[docs/reproduce.md](docs/reproduce.md)**. Once `data/processed/` exists:

### Locally

```powershell
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b; ollama pull llama3.2:3b       # Ollama must be running
uvicorn api.main:app --port 8000 --no-access-log      # terminal 1, docs at http://127.0.0.1:8000/docs
streamlit run app/Home.py                             # terminal 2, http://127.0.0.1:8501
```

On Windows, use `127.0.0.1` rather than `localhost`: `localhost` tries IPv6 first and adds
~2 s to every new connection to Ollama or the API.

### With Docker Compose

```bash
docker compose up --build    # app: http://127.0.0.1:8501 · API: http://127.0.0.1:8000/docs
```

- Two images: `bi-api` (FastAPI + RAG, embedding model baked in, no network access to the
  Hugging Face Hub at runtime; 3.1 GB on disk, mostly PyTorch) and `bi-app` (Streamlit, 0.8 GB).
- `data/processed/` is mounted as a volume (DuckDB read-only); no data is baked into the images.
- Ollama stays on the host and is reached at `host.docker.internal`.
- Ports are published on `127.0.0.1` only.

The images are built and tested in CI on every push. On the development machine the full stack was validated locally without containers.

## Tests and CI

167 pytest tests: data quality, metrics, factor lexicon, RAG pure functions, API (fake state
and mocked LLM), priority score (in-memory DuckDB), app HTTP client (mock transport).
Tests that need the built database or trained models skip themselves when those are absent.

GitHub Actions runs two jobs on every push to `main`:

1. **Unit tests** on a clean Ubuntu machine with Python 3.12 (152 pass, 15 skipped: no data).
2. **Docker**: validates `docker-compose.yml`, builds both images and runs the API, RAG and
   priority tests inside the API image.

## Design choices

- **Figures come from code, prose from the LLM.** Shares and counts shown next to an answer
  are computed from the retrieved data; the prompt forbids percentages.
- **Two retrieval modes.** *Search* (semantic top-k with filters) for specific questions;
  *profile* for "what do people complain about in X" (factors ranked by excess share of
  negatives over positives, with the most typical reviews per factor).
- **Two refusal levels.** No LLM call when the best retrieved review is too far from the
  question (cosine distance > 0.60, fixed a priori); otherwise the LLM may answer
  `NOT ENOUGH EVIDENCE`.
- **One generation at a time.** On a CPU, parallel generations only slow each other down: the
  API holds a single LLM slot (queue timeout → 503) and streams tokens as NDJSON.
- **Privacy by default.** Everything runs locally: Ollama, ChromaDB telemetry off, Hugging
  Face offline in the API, Streamlit usage stats off.

## Limitations

- **RAG faithfulness** averages about 1 on a 0–2 scale: themes are right, citations are
  sometimes attached to the wrong review. Evaluated on 42 questions and 18 rated pairs only.
- **Retrieval refusal threshold:** fixed a priori. An off-topic question was later observed
  at distance 0.606, just above the 0.60 threshold.
- **Latency:** 20–80 s per answer on CPU, mostly prompt evaluation; streaming hides part of it.
- **Lexicon:** regex-based. For example, it cannot yet tell "for my dry lips" (a skin state)
  from "dried out my lips" (an effect).
- **Priority score:** a documented heuristic, not validated against business outcomes;
  its parameters have not been through a sensitivity analysis.
- **Duplicates:** handled by canonical reviews rather than by re-splitting product families;
  some near-identical products sit in different splits (leakage measured as small).
- **Classifier:** DistilBERT probabilities are not calibrated.
- **Scope:** one retailer, English reviews, skincare only.


## Project structure

```text
├── sql/                 numbered SQL pipeline (DuckDB)
├── src/
│   ├── data/            ingestion and cleaning
│   ├── ml/              baseline, metrics, dissatisfaction lexicon
│   ├── nlp/             DistilBERT, embeddings, topics, lexicon evaluation
│   ├── rag/             index, retrieval, generation, evaluation
│   └── priority/        factor table and priority score
├── api/                 FastAPI (schemas, dependencies, routes)
├── app/                 Streamlit app (HTTP client only)
├── docker/              Dockerfiles · docker-compose.yml at the root
├── eval/                RAG question set, model answers, manual rating
├── reports/             metrics as JSON
├── notebooks/           EDA, baseline, Transformer & topics, RAG
├── docs/                reproduce.md and one report per step
└── tests/
```

## Detailed reports

[Data](docs/01_data.md) · [Baseline](docs/02_baseline.md) ·
[Transformer & topics](docs/03_transformer_topics.md) · [RAG](docs/04_rag.md) ·
[API](docs/05_api.md) · [Priority score & app](docs/06_priority_app.md) ·
[Docker & CI](docs/07_docker_ci.md)