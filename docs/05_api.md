# Step 5 — FastAPI service

## Goal
Expose the step-4 pipeline (retrieval, complaint profiles, grounded RAG answers) as a local
REST API that the step-6 Streamlit app will consume.

## Endpoints
| Endpoint | Method | LLM | Purpose |
|---|---|---|---|
| `/health` | GET | no | Chroma doc count, catalog loaded, Ollama reachable, missing models; `ok` / `degraded` (always 200) |
| `/products` | GET | no | products, filter by brand / category / name substring (UI dropdowns) |
| `/brands`, `/categories`, `/factors` | GET | no | lookup lists |
| `/search` | POST | no | semantic top-k reviews + metadata filters (optional MMR) |
| `/profile` | POST | no | complaint profile of a scope: factor stats (share, share_pos, excess) + typical reviews; cached |
| `/ask` | POST | yes | RAG answer: text, citations with review texts, full context, code-computed stats, timings, best_distance |
| `/ask/stream` | POST | yes | same answer as NDJSON events: `meta` (context + stats) -> `token`* -> `done` (or `error`) |

Run: `uvicorn api.main:app --port 8000 --no-access-log` (docs at `/docs`).

## Design decisions
- **State built once** (lifespan): MiniLM + Chroma collection + catalog; `create_app(state_factory)`
  lets tests inject a fake state. Startup 1.8 s (model cached).
- **Catalog in memory**: products / brands / categories read once from DuckDB, connection closed
  (no file lock on `beauty.duckdb` while the API runs, no connection shared across threads).
  Product counts on all displayed reviews; brand / category review counts on canonical reviews
  (step-4 rule); `n_products` from all reviews (products whose reviews are all syndicated copies,
  e.g. Mini Size, are not dropped: Mini Size = 110 products, 7,925 canonical reviews).
- **Scope validation**: exact or case-insensitive match (corrected to the stored spelling, e.g.
  `laneige` -> `LANEIGE`), else 422 with suggestions (substring + difflib). Unknown factors: close
  matches, or the full list.
- **Profile cache**: thread-safe LRU (64), key = deduplicated `Filters`, shared by `/profile` and
  the profile mode of `/ask` (same `per_factor` = 2: the displayed profile is the one the LLM saw).
- **One LLM generation at a time** (`threading.Semaphore(1)`, 60 s queue timeout -> 503): two
  parallel generations on CPU would each be twice as slow. Retrieval runs OUTSIDE the slot, so
  retrieval refusals never wait behind a generation. Single uvicorn worker by design (state and
  semaphore are per process).
- **Streaming = NDJSON** (simpler than SSE for a Python client). Validation and retrieval happen
  before the response starts (real 422s); the LLM slot is taken inside the generator (a client
  disconnecting before the first byte cannot leak it) and released on disconnect; failures after
  the start are sent as an `error` event carrying the status code.
- **Error model**: every error body is `{detail, suggestions}` (FastAPI's validation list is
  flattened). 422 invalid input, 503 LLM busy / Ollama unreachable, 504 Ollama timeout,
  502 other Ollama error, 500 generic `internal error` (traceback only in the local console).
- **Privacy**: `HF_HUB_OFFLINE=1` (no Hugging Face call at startup), no local paths in responses
  or logs, prompt only returned with `include_prompt`.


## Smoke test (real server, development questions only)
| Call | Result |
|---|---|
| lookups | < 2 ms |
| `/search` (Sunscreen filter, k = 3) | 0.74-1.43 s (first filtered query after startup) |
| `/profile` Moisturizers | cold 7.8-20 s (disk cache state), cached 0 ms |
| `/ask` off-topic | refused at retrieval in 1.8-2.0 s, no LLM call, best distance 0.6467 |
| `/ask/stream` white cast, llama3.2:3b | meta 1.3 s, first token 11.3 s, done 24.3 s (743 prompt / 170 generated tokens) |
| `/ask` Drunk Elephant profile, qwen2.5:7b | 64.4 s (retrieval 3.8 s cold, LLM 60.6 s; 1,814 prompt / 76 generated tokens) |
| Ollama stopped | `/health` degraded (ollama_ok false, both models missing), `/ask` 503 "is Ollama running?" |
| invalid inputs | 422 `{detail, suggestions}` (unknown brand -> suggestions, bad model, bad polarity, profile without scope) |

## Tests
`tests/test_api.py`: 23 tests, fake state (no Chroma, MiniLM, DuckDB) and mocked LLM (autouse:
no test can reach Ollama). Health ok / degraded, scope correction and suggestions, profile cache
shared with `/ask`, citations valid / invalid, hidden prompt, retrieval refusal without LLM call,
Ollama errors 503 / 504 / 502, LLM busy, stream event order and text reconstruction, stream
refusal, stream error event + slot released, no internals in 500s. Total suite: 132 tests pass.

## Observations / next
- Profile answers with qwen2.5:7b take ~1 min, mostly prompt evaluation (~1,800 tokens on CPU):
  the UI must use `/ask/stream` (stats and typical reviews appear with `meta` after a few seconds).
- Cold profiles vary 8-20 s: consider prewarming the 13 category profiles in a background thread
  at startup (decide in step 6).
- Off-topic distance 0.6467 is only 0.047 above the 0.60 threshold: `best_distance` is now
  returned to calibrate it later, on a NEW development question set (never on the eval set).
- qwen profile answer was terse (bullet labels + citations, 76 tokens): prompt work for the
  development set, not tuned here.