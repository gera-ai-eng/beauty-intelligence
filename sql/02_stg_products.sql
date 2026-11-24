-- =====================================================================
-- Staging layer: typed copy of raw_products (one row per product).
-- Flags are stored as "0"/"1" in the CSV -> BOOLEAN.
-- =====================================================================
CREATE OR REPLACE TABLE stg_products AS
SELECT
    TRIM(product_id)                                        AS product_id,
    NULLIF(TRIM(product_name), '')                          AS product_name,
    NULLIF(TRIM(brand_id), '')                              AS brand_id,
    NULLIF(TRIM(brand_name), '')                            AS brand_name,

    TRY_CAST(TRY_CAST(loves_count AS DOUBLE) AS BIGINT)     AS loves_count,
    TRY_CAST(rating AS DOUBLE)                              AS product_rating,
    TRY_CAST(TRY_CAST(reviews as DOUBLE) AS INTEGER)        AS product_review_count,

    NULLIF(TRIM(size), '')                                  AS size,
    NULLIF(TRIM(ingredients), '')                           AS ingredients,
    NULLIF(TRIM(highlights), '')                            AS highlights,

    TRY_CAST(price_usd AS DOUBLE)                           AS price_usd,
    TRY_CAST(value_price_usd AS DOUBLE)                     AS value_price_usd,
    TRY_CAST(sale_price_usd AS DOUBLE)                      AS sale_price_usd,

    TRY_CAST(limited_edition   AS DOUBLE) = 1               AS limited_edition,
    TRY_CAST(new               AS DOUBLE) = 1               AS is_new,
    TRY_CAST(online_only       AS DOUBLE) = 1               AS online_only,
    TRY_CAST(out_of_stock      AS DOUBLE) = 1               AS out_of_stock,
    TRY_CAST(sephora_exclusive AS DOUBLE) = 1               AS sephora_exclusive,

    NULLIF(TRIM(primary_category),   '')                    AS primary_category,
    NULLIF(TRIM(secondary_category), '')                    AS secondary_category,
    NULLIF(TRIM(tertiary_category),  '')                    AS tertiary_category
FROM raw_products;