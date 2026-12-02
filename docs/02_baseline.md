# Step 2 — Baseline: negative-review classifier and dissatisfaction factors

## 1. Task and setup
- **Target**: `is_negative = rating <= 2` (3★ excluded: ambiguous, 36% recommend the product).
- **Input**: review text only — `review_title + ". " + review_text` (title empty in ~27% of reviews → body only).
  No metadata: `is_recommended` is target leakage; `skin_type` missingness encodes the period, not the profile.
- **Data**: `sample_ml_reviews` (ratings ≠ 3, ≥ 5 words), split **by product** (70/15/15, seed 42).

| Split | Reviews | Products | % negative | Use |
|---|---|---|---|---|
| train | 70,000 | — | 30.0% (rebalanced) | fit |
| val | 15,000 | — | 11.2% (natural) | model selection + decision threshold |
| test | 15,000 | 311 | 9.8% (natural) | evaluated **once** |

## 2. Model and selection (val)
- TF-IDF word 1–2 grams (`min_df=5`, `max_df=0.9`, sublinear tf) + logistic regression (liblinear).
- Grid: text variant (with / without title) × C ∈ {0.3, 1, 3, 10, 30, 100}, scored on **val PR-AUC**.
- Selection rule fixed **before** extending the grid: smallest C within 0.002 of the best PR-AUC
  (stronger regularization → more stable probabilities and coefficients).

| C | val PR-AUC (title + text) | val PR-AUC (text only) |
|---|---|---|
| 1 | 0.9452 | 0.9238 |
| 3 | 0.9541 | 0.9348 |
| **10** | **0.9577** | 0.9388 |
| 30 | 0.9579 | 0.9385 |
| 100 | 0.9573 | 0.9373 |

- **Title helps** consistently (+0.02 PR-AUC at every C).
- Selected: title + text, **C = 10**, 85,323 features. Dummy (prior) val PR-AUC: 0.112.
- **Decision threshold** tuned on val (max F1 of the negative class): **0.597**. Needed because train is
  rebalanced to 30% negatives: at 0.5 the model over-predicts negatives (val P 0.842 / R 0.927 / F1 0.882 →
  tuned P 0.878 / R 0.912 / F1 0.895).

## 3. Test results (evaluated once)
95% CIs from a **product-level** bootstrap (1,000 resamples; reviews of a product are correlated).

| Metric | Val | Test |
|---|---|---|
| Prevalence | 11.2% | 9.8% |
| PR-AUC | 0.958 | **0.952** [0.939 – 0.961] (dummy 0.098) |
| ROC-AUC | 0.993 | **0.992** |
| Precision / Recall | 0.878 / 0.912 | **0.880 / 0.909** |
| F1 | 0.895 | **0.894** [0.880 – 0.906] |

Confusion matrix (test): TP 1,332 · FN 134 · FP 182 · TN 13,352.
No overfitting to val; the val threshold transfers. The slightly lower test PR-AUC is consistent with the
lower prevalence (ROC-AUC, prevalence-independent, is stable). The F1 CI (±1.3 pt) sets the bar for the
step 3 comparison: smaller gaps are not meaningful (paired bootstrap on the same test set).

## 4. Dissatisfaction factors
### 4.1 What the coefficients say
The largest coefficients are **generic sentiment** ("not worth", "disappointed", "meh" vs "love", "amazing"):
the classifier detects disappointment, not its cause. Bigrams capture negation ("not greasy", "not bad" lean
positive). Actionable signals appear further down the ranking: unmet expectations ("wanted to love"),
no visible effect, skin reactions, returns, value for money, texture, reformulation.

### 4.2 Factor lexicon (`src/ml/factors.py`)
12 families of regex patterns, built from the top negative n-grams + domain terms, applied to normalized text.
**Negation handling** for sensory/physical factors (cue + 3 words masked; "X-free" masked):
mostly removes mentions from positive reviews (texture: −40% tagged reviews, −1.4 pt share of negatives,
lift 1.27 → 1.90).

Computed on the **full `reviews_clean` table** (1,092,411 reviews, natural negative rate 10.4%):

| Factor | % of reviews | % negative | Lift | Share of all negatives |
|---|---|---|---|---|
| skin_reaction | 13.7% | 20.0% | 1.92 | **26.3%** |
| no_effect | 4.5% | **53.5%** | **5.13** | **23.0%** |
| scent | 21.8% | 9.5% | 0.91 | 19.9% |
| hype | 3.7% | 47.9% | 4.59 | 17.0% |
| value | 5.6% | 27.9% | 2.68 | 14.9% |
| texture | 7.2% | 19.9% | 1.90 | 13.7% |
| dryness | 5.0% | 18.8% | 1.80 | 9.1% |
| packaging | 5.5% | 9.7% | 0.93 | 5.1% |
| color_finish | 0.7% | 26.0% | 2.49 | 1.6% |
| reformulation | 0.4% | 44.1% | 4.22 | 1.6% |
| logistics | 0.2% | 26.8% | 2.56 | 0.4% |
| *return_intent (outcome)* | 1.2% | 69.3% | 6.64 | 7.8% |

**80.3%** of negative reviews mention at least one cause factor.

Key findings:
- **no_effect is the main driver**: 23% of all negatives, more than half of its mentions are negative.
- **skin_reaction** is the largest in volume but with a moderate lift: many products *target* acne/redness
  ("cleared my breakouts") — a lexicon cannot tell the condition treated from a reaction caused.
- **reformulation**, **hype**, **value**: rare but strongly negative — would be missed by a volume-only ranking.
- **scent** and **packaging** (lift ≈ 0.9): widely discussed, mostly positively — not global drivers.
- → The step 6 priority score must combine **frequency** and **rate**.

Validation: spot-check of random matches (3 negative + 2 positive per factor): 32/33 negative snippets were
genuine complaints about the factor. Spot-checks also revealed over-broad patterns, fixed and locked by
regression tests ("very dry skin", "worth the hype", "orange scent", "skin damaged", "anti-inflammatory").

## 5. Error analysis (val)
- Errors sit at the **class boundary**: 72% of false negatives are 2★, 74% of false positives are 4★.
- **False positives** = positive ratings containing complaints (14% mention `no_effect` vs 1.2% of true
  negatives); some are **label noise** (5★ "did not work for me… returned") → ceiling for text-only models.
- **False negatives** = polite or mixed complaints with positive vocabulary reversed by contrast
  ("good but over rated", "I like it but…") → bag-of-words ignores word order.
  **Hypothesis for step 3**: a Transformer should mainly recover these.
- Reformulation complaints are over-represented among false negatives (nostalgic tone).

## 6. Limits
- Lexicon = pattern matching: limited context (condition treated vs reaction caused; simple negation window,
  e.g. "not only did it break me out" is wrongly masked). Precision checked qualitatively, not measured.
- Factor statistics are associations, not causal effects; a review can mention several factors.
- Tokenization artifact: "didn't" → "didn" (default TF-IDF token pattern).
- Test covers 311 of the 343 test products (small products absent from the 15k sample).

## 7. Reproduce
```powershell
python -m src.ml.train_baseline     # selection on val, ~1 min -> models/, reports/baseline_selection.json
python -m src.ml.evaluate           # one-shot test evaluation -> reports/baseline_test.json
pytest                              # 36 tests (23 for step 2)
```
Analysis: `notebooks/02_baseline.ipynb`.