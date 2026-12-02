# Step 1 — Data

## Source
Kaggle — *Sephora Products and Skincare Reviews*.
- `product_info.csv`: 8,494 products (full Sephora catalogue).
- `reviews_*.csv` (5 files): 1,094,411 reviews, skincare products only.

Raw files live in `data/raw/` and are not versioned (size + dataset license).

## Pipeline
All tables live in a single DuckDB file (`data/processed/beauty.duckdb`).

| Layer | Objects | Built by | Purpose |
|---|---|---|---|
| raw | `raw_reviews`, `raw_products` | `src/data/ingest.py` | Exact copy of the CSVs, every column as text |
| staging | `stg_reviews`, `stg_products` | `sql/01_*.sql`, `sql/02_*.sql` | Explicit typing with `TRY_CAST`, trimming, normalisation |
| clean | `reviews_clean` | `sql/03_reviews_clean.sql` | Cleaning rules, de-duplication, product join, targets |
| split | `product_split`, view `reviews_with_split` | `sql/04_split.sql` | Train/val/test assignment grouped by product |
| sample | `sample_ml` (manifest), view `sample_ml_reviews` | `sql/05_sample_ml.sql` | Working sample for modelling and fine-tuning |

Run: `python -m src.data.ingest` then `python -m src.data.clean` (~15 s on CPU).
Quality checks: `pytest -v` (13 data tests). EDA: `notebooks/01_eda.ipynb`.

## Cleaning results

| Rule | Description | Rows affected |
|---|---|---|
| R1 | Missing review text | 1,444 |
| R2 | Rating not an integer in [1, 5] | 0 |
| R3 | Missing product_id | 0 |
| R4 | Exact duplicates (author, product, text), earliest kept | 556 |
| **Total kept** | | **1,092,411 (99.82%)** |

Integrity: 0 cast failures, 0 duplicate product ids, 0 reviews without a
matching product, 0 duplicate review ids.

## Dataset profile (`reviews_clean`)

| Metric | Value |
|---|---|
| Reviews | 1,092,411 |
| Products | 2,351 (~465 reviews per product) |
| Authors | 502,564 (~2.2 reviews per author) |
| Period | 2008-08-28 → 2023-03-21 (~84% from 2018 onward) |
| Negative reviews (rating ≤ 2) | 114,011 (10.4%) |
| Review length (words) | p05 = 14 · median = 50 · p95 = 142 |

Rating distribution: 1★ 5.6% · 2★ 4.8% · 3★ 7.5% · 4★ 18.2% · 5★ 63.9%.

## Train / val / test split
Products are assigned to a split with a deterministic hash
(`md5_number(product_id || '|seed=42') % 100`: 70 / 15 / 15 of products).
All reviews of a product go to the same split.

| Split | Products | Reviews | % reviews | % negative |
|---|---|---|---|---|
| train | 1,683 | 815,639 | 74.7% | 10.6% |
| val | 325 | 136,649 | 12.5% | 10.5% |
| test | 343 | 140,123 | 12.8% | 9.1% |

The test set is slightly less negative and has a different category mix
(more Sunscreen, fewer Self Tanners): this reflects between-product variance
with 343 products. The seed was **not** changed to "fix" it (no seed hacking);
test prevalence is reported next to metrics.

## Working sample (`sample_ml`)
Eligible reviews: rating ≠ 3 and ≥ 5 words. Reproducible shuffle by
`md5(review_id || '|seed=42')`.

| Split | Reviews | % negative | Products | Use |
|---|---|---|---|---|
| train | 70,000 | 30.0% (rebalanced) | 1,529 | Model training |
| val | 15,000 | 11.2% (natural) | 303 | Tuning, decision threshold |
| test | 15,000 | 9.8% (natural) | 311 | Final evaluation, same set for all models |
| BERT subset (in train) | 15,000 | 30.0% | — | DistilBERT fine-tuning on CPU |

Only train is rebalanced; predicted probabilities are therefore shifted and the
decision threshold is tuned on val.

## EDA findings
- **Lengths:** negative reviews are slightly shorter (median 47 words) than
  positive (50) and neutral ones (54). Reviews under 5 words are rare (0.15%) and
  mostly meaningful 4–5★ comments; they are excluded only from the modelling
  sample, topic corpus and RAG index.
- **Categories:** highest negative shares in visible-result products —
  Self Tanners 16.0%, High Tech Tools 15.0%, Sunscreen 13.8%. Moisturizers are below
  average (9.8%) but produce the most negatives in volume (~29k).
- **Brands:** largest excess of negatives vs the global rate: Drunk Elephant, The INKEY List,
  Supergoop!, The Ordinary. Partly a category effect (Supergoop! = sunscreen,
  Isle of Paradise = self-tanner, 20.8%). Best: Dermalogica (3.4%), Shiseido, belif.
- **Price:** 11.8% negatives under $20 vs 9.5% above $70 (confounded with brand).
- **Skin type:** weak effect alone (10.0–11.1%). Sunscreen is above average for every skin type.
- **Time:** negative share rose from 6–7% (2008–2012) to 9–12.6%, stable since 2017.
  Skin type is missing for up to 74% of reviews in 2012–2017 and ~1% from 2018:
  missingness encodes the period, not the profile.
- **Labels:** 0.8% of 1★ reviews recommend the product vs 99.9% of 5★; 3★ are split 36/64.
  Contradictory reviews point to non-efficacy pain points (logistics, packaging,
  reformulation, price) and to incentivized reviews (Influenster, free products).

## Decisions and their rationale
- **Target**: `is_negative = rating <= 2`; 3★ excluded from the binary task (ambiguous: 36% recommend).
- **Product-grouped split**: avoids product leakage (~465 reviews per product).
- **`is_recommended` excluded from features**: near-duplicate of the target.
- **Text-only baseline**: `skin_type` missingness depends on the period.
- **Rebalanced train, natural val/test**; metrics: PR-AUC and F1 of the negative class.
- **All years kept**: early years weigh too little to bias results.
- **Transformer max length**: 256 tokens (p95 = 142 words), to confirm with the tokenizer.

## Known limitations
- Associations only, no causal claims (brand, price and category are intertwined).
- Brand excess uses the global rate; a category-adjusted baseline would be fairer.
- Word counts split on spaces (approximation).
- Some labels are noisy (contradictory rating / recommendation); some reviews are incentivized.
- Grouped split is by product, not by time (no temporal validation).