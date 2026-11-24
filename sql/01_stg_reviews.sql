-- =====================================================================
-- Staging layer: typed copy of raw_reviews.
-- The unnamed first column of the CSVs (column00, a pandas index) is dropped.
-- =====================================================================
CREATE OR REPLACE TABLE stg_reviews AS
SELECT
    NULLIF(TRIM(author_id), '')                                   AS author_id,
    TRIM(Product_id)                                              AS product_id,
    NULLIF(TRIM(product_name), '')                                AS product_name,
    NULLIF(TRIM(brand_name), '')                                  AS brand_name,
    TRY_CAST(price_usd AS DOUBLE)                                 AS price_usd,

    TRY_CAST(TRY_CAST(rating AS DOUBLE) AS INTEGER)               AS rating,
    CASE TRY_CAST(is_recommended AS DOUBLE)
        WHEN 1 THEN TRUE WHEN 0 THEN FALSE END                    AS is_recommended,
    TRY_CAST(helpfulness AS DOUBLE)                               AS helpfulness,
    TRY_CAST(TRY_CAST(total_feedback_count     AS DOUBLE) AS INTEGER) AS total_feedback_count,
    TRY_CAST(TRY_CAST(total_neg_feedback_count AS DOUBLE) AS INTEGER) AS total_neg_feedback_count,
    TRY_CAST(TRY_CAST(total_pos_feedback_count AS DOUBLE) AS INTEGER) AS total_pos_feedback_count,

    TRY_CAST(submission_time AS DATE)                             AS submission_date,
    NULLIF(TRIM(review_title), '')                                AS review_title,
    NULLIF(TRIM(review_text), '')                                 AS review_text,

    -- Reviewer profile
    NULLIF(LOWER(TRIM(skin_type)), '')                            AS skin_type,
    NULLIF(LOWER(TRIM(skin_tone)), '')                            AS skin_tone,
    NULLIF(LOWER(TRIM(eye_color)), '')                            AS eye_color,
    NULLIF(LOWER(TRIM(hair_color)), '')                           AS hair_color,

    regexp_extract(filename, '[^/\\]+$')                          AS source_file,

    --kept only to measure cast failures in the cleaning report
    rating          AS _raw_rating,
    submission_time AS _raw_submission_time
FROM raw_reviews;