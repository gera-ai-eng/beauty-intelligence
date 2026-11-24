-- =====================================================================
-- Clean layer: one row per valid, de-duplicated review, enriched with
-- product attributes. This is the table every later step reads from.
--
-- Rules (each one is counted in the cleaning report):
--   R1  review_text is not NULL
--   R2  rating is an integer in [1, 5]
--   R3  product_id is not NULL
--   R4  exact duplicates (same author, product, text) -> keep the earliest
--
-- Short reviews are NOT dropped here: they are flagged with word counts,
-- and the minimum length is decided after the EDA (see sample step).
-- =====================================================================
CREATE OR REPLACE TABLE reviews_clean AS
WITH valid AS (
    SELECT *
    FROM stg_reviews
    WHERE review_text IS NOT NULL
        AND rating BETWEEN 1 AND 5
        AND product_id IS NOT NULL
),
dedup AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY author_id, product_id, review_text
            ORDER BY submission_date NULLS LAST
        ) AS rn
    FROM valid
)
SELECT
    -- Stable identifier, reproducible across runs
    md5(concat_ws('|', d.author_id, d.product_id, d.review_text,
                  CAST(d.submission_date AS VARCHAR)))     AS review_id,

    d.* EXCLUDE (rn, _raw_rating, _raw_submission_time),

    -- Text features used by the EDA and the sampling step
    length(d.review_text)                                  AS text_len_chars,
    len(string_split(trim(d.review_text), ' '))            AS text_len_words,

    -- Targets
    d.rating <= 2                                          AS is_negative,
    CASE WHEN d.rating <= 2 THEN 'negative'
         WHEN d.rating = 3 THEN 'neutral'
         ELSE 'positive' END                               AS sentiment,
    
    -- Product attributes (LEFT JOIN: a review without a product row is kept)
    p.primary_category,
    p.secondary_category,
    p.tertiary_category,
    p.price_usd           AS product_price_usd,
    p.loves_count,
    p.product_rating,
    p.product_review_count,
    p.limited_edition,
    p.is_new,
    p.online_only,
    p.sephora_exclusive
FROM dedup as d
LEFT JOIN stg_products AS p
        ON d.product_id = p.product_id
WHERE d.rn = 1;