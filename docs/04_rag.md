# Step 4 — RAG over cosmetic reviews (retrieval, generation, evaluation)

## 1. Goal and scope
Answer product-insight questions ("does Y leave a white cast?") from customer
reviews, with citations and refusal when the reviews do not support an answer. Constraints: free tools,
local execution, CPU only. Deliverable: retrieval + generation modules, a 42-question evaluation set,
automatic and manual evaluation, a default model for the API (step 5).

## 2. Architecture
question + optional scope (product / brand / category)
  -> router (search | profile)
  -> search: MiniLM query embedding -> ChromaDB top-k under metadata filters
     profile: factor statistics in scope + reviews closest to each factor centroid
  -> prompt (reviews labelled R1..Rn, rules: cite, refuse, no outside knowledge)
  -> Ollama (qwen2.5:7b default, llama3.2:3b fast) -> answer + citations mapped to review_ids
  -> Answer.stats (figures computed by code, never by the LLM)

## 3. Data-quality finding: cross-product syndication (erratum for steps 1-3)
Sephora displays the same review under several variants of a product (full size, mini, refill, set).
`review_id` contains `product_id`, so rule R4 (exact duplicates) did not catch these copies.

| Measure | Value |
|---|---|
| Reviews in duplicate groups (same author, text, date) | 240,973 (22.1%) |
| Non-canonical copies / canonical reviews | 122,419 / 969,992 |
| Largest group | 19 copies |
| Duplicate share: Mini Size / Value & Gift Sets / Moisturizers | 90.7% / 7.6% / 6.5% |
| Eye Care, Lip Balms, Self Tanners | ~0% |
| Product pairs sharing >= 50 texts / across splits | 90 / 40 |

Fix: `sql/06_canonical.sql` keeps one canonical copy per group (the product with
the most reviews, tie: smallest product_id). Product-level views keep every copy (each product really
displays them); brand / category / global aggregates use canonical reviews only.

Leakage sensitivity on the step 2-3 test set (descriptive, stored thresholds, no re-selection):
189 / 15,000 test reviews (1.26%, 34.9% negative) have an identical text in the train sample. The baseline is
perfect on them (memorised n-grams), DistilBERT F1 0.969.

| | PR-AUC full -> without leaked | F1 full -> without leaked |
|---|---|---|
| TF-IDF + LR | 0.9517 -> 0.9482 | 0.894 -> 0.889 |
| DistilBERT | 0.9603 -> 0.9583 | 0.906 -> 0.903 |
| Gap DistilBERT - baseline | +0.0087 -> +0.0101 | +0.012 -> +0.014 |

The step-3 conclusion holds (slightly reinforced). Proper fix kept in the backlog: split by product family
(connected components of products sharing texts) and retrain.

## 4. Local LLM benchmark (Ollama, CPU)
Same RAG-shaped prompt (~900 tokens, 10 reviews), a different product per run (avoids the prompt cache),
model unloaded before each benchmark (true cold load). A first run was invalid: prompts cached by earlier
crashed runs gave 4,000 tok/s for the 7B.

| Model | Load | Prompt tok/s | Generation tok/s | Median total |
|---|---|---|---|---|
| qwen2.5:7b | 7.2 s | 33.5 | 6.8 | 48.6 s |
| qwen2.5:3b | 4.1 s | 75.2 | 14.4 | 19.0 s |
| llama3.2:3b | 4.2 s | 72.8 | 13.3 | 23.5 s |

qwen2.5:3b rejected (dumped all citations at the start instead of per claim). Prompt processing dominates
for 3B models, so context size matters as much as model size.

## 5. Index
One review = one Chroma document (id = review_id, text = title + ". " + body, exactly the embedded text).
Corpus (>= 5 words): all negatives (113,931, embeddings reused from the step-3 cache), all 3-star reviews
(81,700) and up to 20 positives per product (40,993, chosen by md5(review_id)) = 236,624 documents
(211,223 canonical). Build: 30.3 min (embedding 122,693 new reviews ~22 min at ~95/s).
Metadata: product, brand, category, rating, polarity, is_canonical, year, date, one boolean per lexicon-v2
factor, n_factors, BERTopic topic. Cosine space, telemetry disabled.

A factor flags a topic, not a complaint: >= 1 factor on 82.7% of negatives, 70.0% of 3-star and 40.7% of
positives (scent and texture are often praised).

## 6. Retrieval design
- **search**: semantic top-k (k = 8) under metadata filters; optional MMR re-ranking. Without a product
  filter, canonical copies only (`default_dedup`).
- **profile** (scope required): factors ranked by excess share = share among in-scope negatives minus share
  among in-scope positives (raw share if < 10 positives), plus the reviews closest to each factor centroid
  (no review or identical text shown twice) and a `no_factor` group.
- Development observations (dev product LANEIGE Lip Sleeping Mask, excluded from evaluation): specific queries
  retrieve at cosine distance ~0.13, generic "main complaints" queries at ~0.6-0.7 (generic negative reviews,
  MMR barely helps: embedding diversity is not cause diversity) -> profile mode. Raw share over-ranked scent
  (praised even inside negative reviews); excess share fixed it. Residual lexicon issue: `dryness` matches
  the need ("for my dry lips", 20% of positives) as well as the effect ("dried out my lips") -> lexicon v3.
  `no_factor` centroids exposed lexicon blind spots (lip dryness phrasings).
- Latency: unfiltered query 16 ms, filtered 0.4-1 s, profile 0.6-1.5 s (product) to 5-7 s (category).

## 7. Generation design
- Router `auto`: profile if a scope is set and the question contains an overview keyword (main, top, most
  common, biggest, key, overall, summarise...), search otherwise.
- Prompt rules: only the provided reviews, cite every claim as [Rn], a review can praise one aspect and
  criticise another, refuse with "NOT ENOUGH EVIDENCE" when the reviews do not answer, at most 5 bullets.
- Refusal at two levels: retrieval (search mode, best distance > 0.60, fixed a priori, no LLM call) and LLM.
- Profile mode: 2 typical reviews per factor (80 words), plain-language summary, read the no-factor reviews,
  **no percentages** (llama mislabelled one): figures are returned separately in `Answer.stats`.
- Context reduction on the dev product: qwen 111 s -> 67 s per profile answer (2,474 -> 1,646 prompt tokens).

## 8. Evaluation protocol
- **Question set** (`eval/rag_questions.jsonl`, 42, products / brands / categories not used in development):
  17 specific (relevance regex with >= 20 matching negative/neutral reviews in scope), 14 aggregate (2 router
  stress tests without trigger word), 8 unanswerable (4 off-topic, 4 plausible but absent in scope, all
  checked by hand), 3 traps (a praised aspect asked as a complaint). Validation rules fixed before results.
- **Retrieval**: hit@k, precision@k, MRR on regex silver labels vs the in-scope base rate (lift).
- **Answers**: routing, refusals (full / hedged / none), invalid citations, citations per bullet, uncited
  bullets, regex support of citations, percentages quoted in profile answers, latency.
- **Manual rating**: 18 questions x 2 models (11 critical cases selected by fixed rules + 7 random, seed 42),
  faithfulness 0-2, completeness 0-2, behaviour 0/1, rater sees exactly the context the model saw.

## 9. Results
### Retrieval (17 specific questions)
| | hit@3 | precision@8 | precision@3 | MRR@8 | base rate | lift |
|---|---|---|---|---|---|---|
| plain | 1.00 | 0.669 | 0.725 | 0.902 | 0.298 | x2.25 |
| MMR | 1.00 | 0.699 | 0.765 | 0.912 | 0.298 | x2.35 |
Weak questions (precision@8 0.125: S07, S09, S13, S14) have rare topics in scope (base rate 3-12%). MMR gain
is small and inconsistent -> plain search by default.

### Automatic answer checks (42 questions)
| | qwen2.5:7b | llama3.2:3b |
|---|---|---|
| Routing accuracy | 0.952 | 0.952 |
| Unanswerable refused (full) / abstained (full or hedged) | 7/8 / 7/8 | 5/8 / 8/8 |
| Answerable questions refused (full) | 5/34 | 0/34 |
| Answers with an invalid citation | 0 | 0 |
| Citations per bullet / uncited bullets | 3.44 / 1.1% | 1.87 / 9.8% |
| Regex support of citations (specific) | 0.83 | 0.77 |
| Median latency search / profile | 26 s / 52 s | 20 s / 31 s |

### Manual rating (18 questions x 2 models)
| | qwen2.5:7b | llama3.2:3b |
|---|---|---|
| Correct behaviour | 16/18 | 16/18 |
| Faithfulness, all answered (n) | 1.08 (12) | 0.81 (16) |
| Faithfulness, random sample P2 | **1.14** | 0.57 |
| Faithfulness, critical cases P1 | 1.00 | 1.00 |
| Fully faithful / at least one unsupported claim | 33% / 25% | 17% / 33% |
| Completeness | 1.75 | 1.62 |
Paired behaviour: 1 win each (S07: llama denied an adhesion failure reported in R1; S14: qwen cited reviews
unrelated to stickiness), 16 ties. Both models handled all traps and off-topic questions; both failed the
near-domain question (Sephora return policy): anecdotes were turned into policy rules.

### Error typology (rater notes)
- Wrong citation for a correct theme (most frequent): A01, A02, A05, A11, S04, S14.
- Inverted reading: llama S04 (R7), T03 (R4); qwen U03 ("covers warranty" while R3 says no warranty).
- Invented counts: llama "5 of 8", "6 out of 8".
- Internal contradiction: qwen S10 (last bullet contradicts bullet 2).
- Format: llama cites "(R4, R3)" without brackets (S10).

## 10. What the automatic metrics got wrong (calibrated by the manual rating)
- Starts-with refusal detection missed end-of-answer abstentions (llama on U02, U05, S13); qwen's two
  "false refusals" (S09, S13) were judged justified. A hedge is not a proof of abstention either: llama adds
  the sentinel to 7 answerable answers, and its hedged U03 still asserts invented details.
- Regex citation support penalised correct "absence" answers (llama S13: 0.14 regex, 2/2 manual) -> reported
  as regex support, not faithfulness.
- The percentage check fired on a product name ("Niacinamide 10%") -> percentages already in the question
  are ignored.
- The "dump" metric (> 4 ids on a bullet) penalised legitimate yes/no answers citing every supporting review
  -> removed.

## 11. Decision
**qwen2.5:7b is the API default** (faithfulness 1.14 vs 0.57 on the random sample, 1% vs 10% uncited
bullets, no invented counts), at 1.3-1.7x the latency. llama3.2:3b stays available as a fast option; the
API will stream tokens to hide latency and cache profiles per scope.

## 12. Limitations
- Small evaluation (42 questions, 36 manually rated answers, one rater); P1 is deliberately biased to hard
  cases; differences on 7 random questions are indicative, not significant.
- Silver labels from regexes (negated mentions count as relevant).
- Retrieval refusal threshold (0.60) blocks only 1/8 unanswerable questions; best distance is not yet stored
  in answers, so it cannot be calibrated.
- Positives capped at 20 per product: excess-share ranking is noisy at product level.
- Lexicon v2 dryness confuses need and effect.

## 13. Next steps
- Citation verification (claim vs cited review similarity) to flag weak citations.
- System rule "reviews are individual experiences, not official policies or facts".
- One claim per bullet, at most 3 citations.
- Store best retrieval distance; calibrate the refusal threshold on a new development question set.
- Router improvement (A13/A14) on that development set, never on the evaluation set.
- Backlog: product-family split + retrain; lexicon v3; DistilBERT calibration.

## 14. Reproduce
python -m src.rag.bench_llm
python -m src.rag.index                       # then --sync-canonical after sql/06
python -m src.rag.validate_questions
python -m src.rag.evaluate_rag                # resumes from eval/runs/answers_*.jsonl
python -m src.rag.rating_sheet [--score]
python -m pytest -q                           # 109 tests