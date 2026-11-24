-- =====================================================================
-- Train / val / test split, GROUPED BY PRODUCT.
-- =====================================================================
CREATE OR REPLACE TABLE product_split AS
WITH buckets AS(
    SELECT DISTINCT
        product_id,
        md5_number(product_id || '|seed=42') % 100 AS bucket
    FROM reviews_clean
)
SELECT
    product_id,
    CASE WHEN bucket < 70 THEN 'train'
         WHEN bucket < 85 THEN 'val'
         ELSE 'test' END AS split
FROM buckets;

-- A view stores the query, not the data
CREATE OR REPLACE VIEW reviews_with_split AS
SELECT r.*, s.split
FROM reviews_clean AS r
JOIN product_split AS s USING(product_id);