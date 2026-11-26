-- 06_canonical.sql
-- Cross-product syndication: Sephora displays the same review under several
-- product variants (sizes, refills, sets). 22% of reviews_clean texts appear
-- under >= 2 products. One canonical row per (author_id, review_text,
-- submission_date): the copy attached to the product with the most reviews
-- (tie: smallest product_id), i.e. usually the full-size product.
-- Use canonical rows for cross-product aggregates (brand, category, global);
-- product-level views keep all rows (each product really displays them).
CREATE OR REPLACE TABLE review_canonical AS
WITH product_size AS (
    SELECT product_id, count(*) AS n_product_reviews
    FROM reviews_clean
    GROUP BY product_id
)
SELECT r.review_id,
       md5(concat_ws('|', r.author_id, r.review_text,
                     CAST(r.submission_date AS VARCHAR)))          AS dup_key,
       count(*) OVER (PARTITION BY r.author_id, r.review_text,
                                   r.submission_date)              AS dup_group_size,
       row_number() OVER (PARTITION BY r.author_id, r.review_text, r.submission_date
                          ORDER BY p.n_product_reviews DESC, r.product_id) = 1
                                                                   AS is_canonical
FROM reviews_clean r
JOIN product_size p USING (product_id);

CREATE OR REPLACE VIEW reviews_canonical AS
SELECT r.*
FROM reviews_clean r
JOIN review_canonical c USING (review_id)
WHERE c.is_canonical;