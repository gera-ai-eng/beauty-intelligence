# Step 3 — Transformer vs baseline, themes, lexicon v2

**Question.** Does a fine-tuned Transformer beat the TF-IDF + logistic regression baseline on the
negative-review task, and *where*? What complaint themes exist in negative reviews that the step-2
factor lexicon misses?

**Answers in one paragraph.** A DistilBERT fine-tuned on CPU with 4.7× less training data improves
the baseline slightly but significantly on the same test set (PR-AUC +0.009, 95% paired product
bootstrap CI [+0.001, +0.018]; F1 +0.012 [+0.001, +0.024]). The gain comes from false positives
(182 → 135), not false negatives (134 → 140). The two models make largely different errors
(343 errors change status, 124 are shared), much of it at the decision boundaries. BERTopic on
113,931 negative reviews finds 87 topics; 28 were not covered by the lexicon, revealing five
missing complaint families (skin-type mismatch, condition not treated, tool defect, underfill,
ethics/sustainability). A lexicon v2 built from them is precise (lift 3.8–4.5 for four of the five
new families) and makes `skin_reaction` more specific (lift 1.92 → 2.50).

---

## 1. Environment

- Python 3.12.10
- New dependencies: `torch==2.15.0+cpu`, `transformers==5.22.2`, `tokenizers==0.23.3`,
  `sentence-transformers==6.3.0`, `bertopic==0.17.4`, `umap-learn==0.6.0`.
- **HDBSCAN from scikit-learn** (`sklearn.cluster.HDBSCAN`), not the `hdbscan` package:
problem  with its compiled extension. Same algorithm; scikit-learn is used everywhere for identical results.

## 2. Transformer setup

### 2.1 Sequence length
DistilBERT tokenizer (`distilbert-base-uncased`) on the modelling sample, title + text:

| Subset | p50 | p95 | p99 | > 256 tokens |
|---|---|---|---|---|
| train | 67 | 182 | 286 | 1.48% |
| train / negatives | 65 | 175 | 270 | 1.22% |
| train / positives | 67 | 185 | 292 | 1.59% |
| val / test | 69 / 68 | 184 / 181 | 288 / 281 | 1.48% / 1.49% |

`max_length = 256` confirmed: 1.5% truncated, and negatives are not longer than positives, so
truncation does not penalise the class of interest.

### 2.2 CPU budget and batching
Measured on a laptop CPU (8 threads):

| Seq. length | 32 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|
| s / step | 0.99 | 1.29 | 2.12 | 3.10 | 5.13 | 7.73 |

Epoch estimate on the 15k `bert_subset` (real lengths):

| Batching | Mean padded length | min / epoch |
|---|---|---|
| Fixed padding to 256 | 256 | 120.8 |
| Dynamic padding, random batches | 191 | 82.4 |
| **Dynamic padding, length-grouped batches** | **81** | **31.4** |

Random batches recover little: a batch of 16 contains a > 192-token review about half the time.
Length grouping (shuffle → sort within mega-batches of 800 → shuffle batch order) divides training
time by 2.6; it made full fine-tuning feasible on CPU without freezing layers.

### 2.3 Training (`src/nlp/train_transformer.py`)
- `distilbert-base-uncased` (base, not an SST-2 checkpoint), full fine-tuning, 2 epochs (fixed in
  advance), AdamW lr 2e-5, weight decay 0.01 (not on bias/LayerNorm), linear warmup 10% then decay,
  grad clipping 1.0, unweighted cross-entropy (train already rebalanced to 30% negatives), seed 42.
- Hand-written PyTorch loop (no `Trainer`): explicit control of batching, checkpoints per epoch with
  optimizer/scheduler state (`--resume`), `--limit` smoke test.
- Selection on val PR-AUC with the baseline plateau rule (earliest epoch within 0.002 of best).

| Epoch | Val PR-AUC | Val ROC-AUC |
|---|---|---|
| 1 | 0.9598 | 0.9949 |
| **2 (selected)** | **0.9723** | **0.9961** |

~31 min per epoch (as benchmarked) + ~7.5 min val inference per epoch. Val PR-AUC was still rising;
a 3rd epoch was not run (budget fixed in advance, scheduler already at 0 → full rerun needed).

### 2.4 Threshold and test (`src/nlp/evaluate_transformer.py`)
Threshold tuned on val (max F1 of the negative class): **0.972** (val F1 0.931 vs 0.916 at 0.5).
Test evaluated once (same `--force` guard and report keys as the baseline).

## 3. Results on the test set (15,000 reviews, 311 products, 9.8% negative)

| | Baseline TF-IDF + LR (70k train) | DistilBERT (15k train) |
|---|---|---|
| PR-AUC [95% product bootstrap CI] | 0.952 [0.939–0.961] | **0.960** [0.949–0.970] |
| ROC-AUC | 0.992 | 0.994 |
| Precision / Recall | 0.880 / 0.909 | 0.908 / 0.905 |
| F1 [95% CI] | 0.894 [0.880–0.906] | **0.906** [0.891–0.920] |
| F1 at threshold 0.5 | — | 0.902 (P 0.858 / R 0.952) |
| TP / FN / FP / TN | 1,332 / 134 / 182 / 13,352 | 1,326 / 140 / 135 / 13,399 |
| Training / inference (15k) | ~1 min / < 1 s | ~63 min / 8.2 min |

### 3.1 Paired comparison (`src/nlp/compare_models.py`)
Separate CIs overlap, which says nothing about the difference: both models are scored on the same
products. Paired product-level bootstrap (1,000 resamples, DistilBERT − baseline):

| Δ | Point | 95% CI | P(Δ ≤ 0) |
|---|---|---|---|
| PR-AUC | **+0.0087** | [+0.0007, +0.0176] | 0.015 |
| F1 | **+0.0121** | [+0.0010, +0.0241] | 0.016 |

Small but significant improvement, obtained with 4.7× less training data. Note: this compares two
CPU-affordable configurations, not two models trained on the same data volume.

### 3.2 Val → test shift
DistilBERT drops more from val to test (F1 0.931 → 0.906, PR-AUC 0.972 → 0.960) than the baseline
(0.895 → 0.894). The tuned threshold (0.972) sits where probabilities are saturated (rebalanced
train, very confident model), so it transfers poorly: on test it barely beats 0.5 (0.906 vs 0.902).

## 4. Error analysis (test, read-only)

### 4.1 Error sets at each model's tuned threshold

| Set | Meaning | n | 1★ / 2★ or 4★ / 5★ |
|---|---|---|---|
| fn_both | missed by both | 63 | 8 / 55 |
| fn_fixed | baseline FN, DistilBERT correct | 71 | 19 / 52 |
| fn_new | baseline correct, DistilBERT FN | 77 | 24 / 53 |
| fp_both | false alarm for both | 61 | 49 / 12 |
| fp_fixed | baseline FP, DistilBERT correct | 121 | 80 / 41 |
| fp_new | baseline correct, DistilBERT FP | 74 | 44 / 30 |

Same prediction for 97.7% of reviews, but rankings differ (Spearman 0.71): the models are
complementary.

### 4.2 Boundary effect
65% of `fn_new` (50/77) have a DistilBERT probability in [0.5, 0.972): they are lost to the
threshold, not misread. 43–61% of the changing sets have a baseline probability in [0.4, 0.8].
Much of the error churn happens at the two decision boundaries.

### 4.3 Hypothesis "DistilBERT fixes contrast / polite false negatives"
- With a regex contrast cue (but, however, although, unfortunately…), **not supported**: 73% of
  `fn_fixed` vs 70% of `fn_new`. The cue marks errors of *both* models (70–82%) vs correct
  predictions (42–59%): mixed reviews are the hard core for both approaches.
- Spot-checks (8 reviews per set, seed 42) show the cue was too coarse — "but" is in 59% of correct
  negatives. What matters is **which side of the contrast wins**:
  - `fn_fixed`: 7/8 follow "I liked X **but** Y is a deal breaker" ("LOVED it at first… EXCEPT it
    goes bad", baseline p = 0.05), plus complaints without negative words ("2 months later, same
    dark spots"). Factor-wise, `fn_fixed` mention more explicit causes than `fn_both` (75% vs 48%;
    no_effect 21% vs 11%, texture 14% vs 3%).
  - `fp_fixed`: hedged 4–5★ ("didn't do much, but healthier looking skin", "eh it's good ig") and
    *treated* conditions: "the biggest difference was the **redness reduction**" (5★) fools the
    baseline (p = 0.70) and the `skin_reaction` lexicon, not DistilBERT (p = 0.00).
  - `fn_new`: mostly threshold effect; genuine misses are lukewarm 2★ and an out-of-lexicon
    complaint ("not recyclable packaging… deal breaker", p = 0.00). `hype` is over-represented
    (14% vs 3–5%): "overhyped/overrated" are strong TF-IDF features that DistilBERT weighs less.
  - `fn_both`: 6/8 are neutral-to-positive text under a 2★ rating ("Nice product", "It's good, but
    not great") → label noise, the irreducible part.
- Conclusion: the hypothesis holds qualitatively at the review level (DistilBERT reads contrast and
  negation), but the aggregate FN count does not move because the high threshold gives back what
  the model gains. Set sizes are 60–120 reviews: these breakdowns are descriptive.

## 5. Themes in negative reviews (BERTopic)

### 5.1 Setup (`src/nlp/embeddings.py`, `src/nlp/topics.py`)
- Corpus: all negative reviews of `reviews_clean` (rating ≤ 2, ≥ 5 words), title + text,
  **113,931 reviews** (descriptive, unsupervised analysis: no label is predicted, so using all
  products leaks nothing).
- Embeddings: `all-MiniLM-L6-v2`, L2-normalised, cached (`data/processed/embeddings/`, 19.9 min,
  ~95 reviews/s; cache validated against the ordered review_ids; reused for RAG in step 4).
- UMAP (15 neighbours, 5 dims, min_dist 0, cosine, seed 42) → HDBSCAN (min_cluster_size 200,
  min_samples 10, kd-tree) → c-TF-IDF (1–2-grams, English stop words, min_df 10,
  reduce_frequent_words). Fit 5.6 min.
- Analysis on raw topics (outliers excluded); an outlier-reduced assignment is also saved.
- Lexicon comparison: per topic, share of each factor, lift, dominant factor; a topic is
  **covered** if one factor reaches 30% of its reviews.

### 5.2 Results
87 topics, 33.5% outliers, **59/87 topics covered** (71.0% of in-topic reviews). Covered topics
validate the lexicon (scent 92%, value 84%, packaging 78%, reformulation 73%, sticky / greasy /
pilling 89–95% texture, hype 77%, "broke out" 74% skin_reaction).

The 28 uncovered topics fall into three types:

| Type | Examples | Interpretation |
|---|---|---|
| Product type / brand | lips (5,308), makeup remover, exfoliants, foundation & primer, SPF, mists, Glow Recipe, Ultra Repair | Sentence embeddings cluster by *what is discussed*, not *why*; complaints are spread across factors (any-factor 70–85%). Useful for per-product-type views (step 6), not a lexicon gap |
| **Missing complaint families** | oily / combination skin; devices (battery, charge, rust); half-empty jars / air; cruelty-free, vegan; microplastics, polyethylene; "doesn't hydrate / moisturize / absorb"; gritty, pasty, heavy; shades for fair / dark skin | Real lexicon gaps (§6) |
| No cause / meta | "nope", "just okay", "wasn't a fan", "zero stars"; fake reviews; Influenster free samples | Pure sentiment (the ~20% of negatives without factor) and review provenance (possible incentivised-review bias) |

**The step-2 `skin_reaction` ambiguity is resolved by the topics:** reactions *caused* by the
product (topic 16 "broke out", 9 "sensitive skin") are separated from conditions *not treated*
(23 "help / reduce redness", 20 dark spots, 0 dark circles). Topic 23 is 75% `skin_reaction` for
the v1 lexicon although its keywords say "did not reduce redness".

## 6. Lexicon v2 (`src/ml/factors.py`)

### 6.1 Design
- v1 frozen and default (`tag_factors(..., version=1)`): all step-2 numbers and regression tests
  are unchanged.
- New families: `skin_type_mismatch` ("not for oily skin", "too rich for my combination skin"),
  `condition_not_treated` (condition word within 4 words of an inefficacy marker, "same dark
  spots", "redness still there"), `tool_defect`, `underfill`, `ethics_sustainability`.
- `skin_reaction` restricted to reactions caused by the product (bare "redness", "breakouts",
  "bumps" replaced by "gave me breakouts", "made my skin red", "new pimples"…).
- Extra terms: texture (gritty, grainy, pasty, chalky, heavy), no_effect (doesn't hydrate /
  moisturize), color_finish (shade vs fair / dark skin).
- **v1 defect found and fixed in v2:** two v1 patterns contain their own negation
  ("doesnt absorb" in texture, "not moisturizing" in dryness) but sit in NEGATABLE families, so the
  negation mask erased them before matching: dead code with `handle_negation=True`. v2 adds
  "raw" patterns matched on the unmasked text. A test documents the v1 behaviour.
- 34 regression cases (positives and traps per family, including the spot-check reviews).
  v2 is ~2× slower than v1 (proximity patterns): ~4 min on 1.09M reviews.

### 6.2 Evaluation on the full `reviews_clean` (`src/nlp/lexicon_eval.py`)
v1 figures reproduce step 2 exactly. Base negative rate 10.4%.

| Factor | % reviews v1 → v2 | % neg v1 → v2 | Lift v1 → v2 | Share of negatives v1 → v2 |
|---|---|---|---|---|
| no_effect | 4.5 → 4.9 | 53.5 → 53.1 | 5.13 → 5.09 | 23.0 → 24.9 |
| skin_reaction | 13.7 → 8.5 | 20.0 → **26.1** | 1.92 → **2.50** | 26.3 → 21.3 |
| texture | 7.2 → 8.1 | 19.9 → 20.7 | 1.90 → 1.98 | 13.7 → 16.1 |
| **skin_type_mismatch** | — → 0.9 | — → 47.1 | — → **4.52** | — → **4.3** |
| **condition_not_treated** | — → 0.6 | — → 42.5 | — → 4.08 | — → 2.3 |
| **tool_defect** | — → 0.1 | — → 45.8 | — → 4.39 | — → 0.6 |
| **underfill** | — → 0.1 | — → 39.1 | — → 3.75 | — → 0.5 |
| **ethics_sustainability** | — → 1.2 | — → 7.6 | — → **0.73** | — → 0.8 |
| color_finish | 0.7 → 0.7 | 26.0 → 26.3 | 2.49 → 2.52 | 1.6 → 1.7 |
| scent, hype, value, dryness, packaging, reformulation, logistics, return_intent | unchanged | | | |

- Negatives with ≥ 1 cause factor: 80.3% → 81.4%.
- **skin_reaction trade-off:** of the 149,609 v1 matches, 60.5% are kept, 0.6% move to
  `condition_not_treated`, 38.9% (58,148) are dropped. The dropped reviews are 10.6% negative —
  the base rate: on average they carried no dissatisfaction signal, which justifies the
  restriction. Cost: ~6,200 negatives (some genuine reactions, e.g. "redness everywhere") are no
  longer tagged → precision up, recall down, assumed.
- `ethics_sustainability` has lift < 1 like scent and packaging: mostly praised ("love that it's
  vegan"), real complaints are a minority. Kept as a descriptive family.

### 6.3 Topic coverage
59 → **63/87 topics covered**: 12 gained, 8 lost. The 12 gained are exactly the gaps found
(hydration ×2, oily skin, devices, gritty, underfill, heavy / pasty / not absorbing ×3,
ethics ×2). The 8 lost all come from the stricter `skin_reaction`, several just under the threshold
(topic 4 at 0.297). The share of in-topic reviews in covered topics drops (71.0% → 66.6%): the
fixed 30% threshold makes this aggregate unstable, so the gained topics are the meaningful result.
Still uncovered (24): product types, brands, no-cause sentiment, meta reviews, and one possible
v3 family: controversial ingredients (silicones / dimethicone, mineral oil).

v2 is frozen as evaluated (no tuning on its own evaluation).

## 7. Limitations and next steps
1. **Calibration** of DistilBERT (Platt / isotonic on val) — top priority given the saturated
   threshold and the boundary churn.
2. **Ensemble** baseline + DistilBERT (weight and threshold on val, evaluated once on test as a
   third model) — motivated by the complementary errors.
3. Lexicon v3: recall of `condition_not_treated`, re-admitting reaction forms of "redness"
   ("redness after / from"), controversial-ingredients family.
4. 3rd epoch for DistilBERT (val PR-AUC still rising).
5. Incentivised reviews (Influenster, free samples) as a data-quality flag.
6. Cost: DistilBERT ≈ 1 h training + 30 ms / review on CPU vs instant baseline → baseline for bulk
   scoring, DistilBERT where precision matters.

## 8. Reproduce
```powershell
python -m src.nlp.train_transformer           # ~80 min (--limit 400 --epochs 1 for a smoke test)
python -m src.nlp.evaluate_transformer        # threshold on val + test once (~8 min)
python -m src.nlp.compare_models              # paired bootstrap + error sets (< 1 min)
python -m src.nlp.embeddings                  # MiniLM embeddings of negatives (~20 min, cached)
python -m src.nlp.topics                      # BERTopic (~6 min)
python -m src.nlp.lexicon_eval                # lexicon v1 vs v2 (~10 min)
pytest -q                                     # 82 tests
```