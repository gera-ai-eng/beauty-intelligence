-- =====================================================================
-- Working samples for modelling and fine-tuning.
--
-- Eligible reviews: rating <> 3 (binary target) and >= 5 words (EDA decision).
-- Sizes (documented in docs/data_report.md)
--
-- Only train is rebalanced: val/test keep the real distribution so that
-- metrics reflect real conditions. Predicted probabilities will be shifted
-- upward; the decision threshold is tuned on val in step 2.
-- =====================================================================
CREATE OR REPLACE TABLE sample_ml AS
WITH eligible AS (
    SELECT review_id, split, is_negative,
           md5(review_id || '|seed=42') AS shuffle_key
    FROM reviews_with_split
    WHERE rating <> 3
        AND text_len_words >= 5
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY split, is_negative ORDER BY shuffle_key) AS rn_class,
           ROW_NUMBER() OVER (PARTITION BY split              ORDER BY shuffle_key) AS rn_split
    FROM eligible
)
SELECT
    review_id,
    split,
    -- BERT subset: the first rows of each class in train
    split = 'train'
        AND rn_class <= CASE WHEN is_negative THEN 4500 ELSE 10500 END AS in_bert_subset
FROM ranked
WHERE (split = 'train' AND is_negative     AND rn_class <= 21000)
   OR (split = 'train' AND NOT is_negative AND rn_class <= 49000)
   OR (split IN ('val', 'test')            AND rn_split <= 15000);

-- Full review rows for the sample
CREATE OR REPLACE VIEW sample_ml_reviews AS
SELECT s.split, s.in_bert_subset, r.*
FROM  sample_ml AS s
JOIN reviews_clean AS r USING (review_id);