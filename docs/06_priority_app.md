# Step 6: priority score + Streamlit app

## 1. Goal

Turn the step 1-5 building blocks into a product view:

- a **priority score** that ranks product issues (which factor to fix first, for which
  product / brand / category), combining complaint RATE and FREQUENCY;
- a **Streamlit app** consuming the API only (Ask with streaming, Priorities, Profile, Search).

## 2. Priority score

### 2.1 Inputs

- `review_factors` (DuckDB): lexicon v2 flags for every review with >= 5 words, all ratings
  (1,090,747 rows, 17 factors + `n_cause_factors`), same text as the RAG index
  (`build_text`, title + body), negation-aware. Built by `src/priority/factors_table.py`
  in 7 min 18 s (~2,500 reviews/s).
- Sanity check: negatives with >= 1 cause factor **81.4%** (step 3 reference: 81.4%),
  3 stars 69.6%, positives 42.1%.
- Canonical join: 968,453 canonical rows (cross-product rule of step 4).

### 2.2 Formula (heuristic, for ranking only)

For every scope (global, 13 categories, 142 brands, 2,351 products) and factor:

```
score = max(wilson_lb(k_neg / n_neg) - share_pos, 0) * ln(1 + k_neg) * severity * max(impact, 0)
```

| Component | Definition | Role |
|---|---|---|
| specific rate | Wilson 95% lower bound of the share of negatives (1-2★) mentioning the factor, minus its share among positives (4-5★); share_pos = 0 if < 10 positives | RATE, specific to complaints (a factor is a topic mention, not a complaint); small samples penalised |
| frequency | ln(1 + k_neg) | VOLUME, log so big scopes do not crush the rest |
| severity | P(1★ \| neg, factor) / P(1★ \| neg), global per factor | 1★ vs 2★ |
| rating impact | mean rating without the factor - with it, inside the scope, shrunk toward the global impact (m = 30) | effect on the rating |

- Scored only when k_neg >= 10; `return_intent` (outcome) keeps its stats, no score.
- Global / category / brand: canonical reviews; product: all displayed reviews.
- `over_index = rate_lb / rate_parent` (parent = global for categories and brands, the
  product's category for products): drives the **specific view** (over_index >= 2, still
  sorted by score). Not used in the score: unbounded when the parent rate is tiny (54x).
- BERTopic topics are not in the score (they exist for negatives only, no positive baseline,
  no rating impact). Kept for a future factor x topic drill-down.

Output: table `priority_scores` (42,619 rows = 17 factors x 2,507 scopes, 3 s) and
`reports/priority_summary.json` (formula, parameters, rankings, no local paths).

### 2.3 Results

Global ranking (100,399 canonical negatives):

| Factor | k_neg | rate | share_pos | severity | impact | score |
|---|---|---|---|---|---|---|
| no_effect | 25,456 | 25.4% | 1.5% | 1.02 | 1.82 | 4.43 |
| hype | 16,543 | 16.5% | 1.5% | 0.97 | 1.50 | 2.09 |
| skin_reaction | 21,015 | 20.9% | 6.7% | 1.16 | 0.63 | 1.01 |
| value | 14,981 | 14.9% | 3.8% | 1.05 | 0.88 | 0.97 |
| skin_type_mismatch | 4,118 | 4.1% | 0.3% | 0.98 | 1.59 | 0.48 |
| ... | | | | | | |
| scent | 20,098 | 20.0% | 21.8% | 0.85 | 0.06 | 0.00 |
| packaging | 5,161 | 5.1% | 5.3% | 0.78 | 0.12 | 0.00 |

- **Scent scores 0**: mentioned more often in positives (21.8%) than in negatives (20.0%),
  consistent with its step-2 lift of 0.91. The positive baseline does its job.
- **no_effect dominates** 11 of 12 scored categories (Self Tanners: value; Sunscreen: hype).
  True signal ("it does not work" is the first cause of dissatisfaction) but uninformative
  alone -> specific view.
- Top product issue: **LANEIGE Water Bank Blue Hyaluronic Cream x reformulation**
  (102 of 146 negatives, score 7.01).
- Specific view surfaces concrete, actionable issues: reformulations (Peace Out Salicylic Acid
  Serum, Sunday Riley Ceramic Slip 92 complaints, Murad Mattifier 57, fresh Sugar Lip Balm 49,
  Supergoop! CC Screen 82; 29 products in total), colour/finish on tinted products (tarte Youth
  or Dare C-Serum, WASO Color Control), underfill on a lip balm, tool defect on an eye cream.
- "Shop by Concern" (2 canonical negatives) has no scored factor: navigation category, like
  Mini Size.
- Brand: Peace Out x no_effect 7.69 (54.4% of negatives, over-index 2.05); return intent is
  under-represented (over-index 0.43).

### 2.4 Tests

`tests/test_priority.py` (12): hand-built in-memory DuckDB (160 reviews) covering the SQL
(UNPIVOT, canonical filter: product k = 15 vs brand k = 5 for the same copies), Wilson
values, eligibility, zero excess, formula, global severity, shrinkage bounds, parent rates,
names, JSON safety.

## 3. API (version 0.6.0)

- `priority_scores` read once at startup (0.11 s, 12 MB), held in memory; missing table ->
  API starts, `/health` degraded (`priority_ok: false`), priority endpoints 503.
- `GET /priority?level=&name=&view=&limit=`: factors of one scope + outcome rows; scope name
  validated and corrected like the other endpoints (422 + suggestions).
- `GET /priority/top?level=&factor=&brand=&category=&view=&limit=`: cross-scope ranking
  (~10 ms); filters incompatible with the level -> explicit 422.
- **Category prewarm**: daemon thread at startup, largest category first, skips Mini Size and
  Shop by Concern, same cache key as `/profile` and `/ask`; `BI_PREWARM=0` disables it (tests);
  progress in `/health`. Real server: **11/11 category profiles in 53.4 s**; Moisturizers
  `/profile` from 8-20 s cold to **0.1 ms**.
- Tests: 12 new API tests (35 in `test_api.py`).

## 4. Streamlit app

`streamlit run app/Home.py` (127.0.0.1:8501). The app depends on the API only
(`BI_API_URL`, default `http://127.0.0.1:8000`), no import from `src/`.
`.streamlit/config.toml` disables usage statistics (nothing leaves the machine).

| Page | Endpoint | Content |
|---|---|---|
| Home | /health, /priority | status, key figures, global top complaint drivers |
| Ask | /ask/stream | scope, question, model (qwen default, llama fast), mode; context + code statistics as soon as retrieval ends, tokens live, cited reviews expandable, refusal explained, timings; result kept in session_state |
| Priorities | /priority, /priority/top | by scope (score / specific view, components table), rankings across scopes with level-aware filters |
| Profile | /profile | excess (or raw share if < 10 positives) per factor, typical reviews per factor, no-factor group |
| Search | /search | all metadata filters, cosine distance per hit vs the 0.60 refusal threshold |

- `app/api_client.py`: pure httpx client, one `ApiError(status, detail, suggestions)`
  (status 0 = unreachable), NDJSON stream parser, empty values dropped, 10 tests with
  `httpx.MockTransport`.
- `app/ui.py`: cached client and lookups, consistent error display (unreachable / 422 with
  suggestions / 503 / 504), scope picker, review cards (Markdown / LaTeX escaped), bar chart.
- Charts: single-series bars in teal #2a9d8f (palette validator: pass on light and dark
  surfaces, distinct from the model colours qwen #257de0 / llama #f47230), order computed in
  pandas (Vega-Lite cannot sort a layered chart whose text layer is filtered), value labels
  on the top 5 bars only in the theme text colour, 15% headroom, 5 ticks, tooltips.

### Manual checks (development questions only)

- Ask, Drunk Elephant profile, qwen2.5:7b: context ready 5.1 s (brand profile cold), first
  token 67.6 s, total 78.6 s, 12 context reviews, all citations valid. Answer still terse
  (bullet labels + citations): RAG backlog.
- Off-topic question: refused at retrieval, no LLM call; Search shows best distance
  **0.606**, only 0.006 above the 0.60 threshold (step 5: 0.647) -> calibration needed.
- Ollama stopped: sidebar "Ollama not reachable", Ask disabled, other pages work.
- API stopped: "API unreachable ... start uvicorn" in page and sidebar.
- Priorities, Profile, Search: all expected values reproduced (Peace Out specific view keeps
  only no_effect; 29 specific reformulation products; CAY SKIN Isle Body Oil: 9 positives
  -> raw share ranking).


## 5. Limits and next steps

- Score weights are heuristic (multiplicative, unit weights); no ground truth to tune them.
  Sensitivity analysis (rank stability under m, MIN_K, alternative severity) would strengthen it.
- Lexicon recall limits the score (17% of negatives with no factor in the Drunk Elephant
  profile); lexicon v3 candidates from step 3 still apply.
- Product rates use all displayed reviews while their parent (category) uses canonical ones.
- No brand x category level (e.g. brands with the most issues in Sunscreen).
- Profile answers of qwen remain terse; retrieval refusal threshold has a thin margin.