"""Build the staging and clean tables, then write a cleaning report."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import duckdb

from src.config import DB_PATH, PROCESSED_DIR, SQL_DIR

logger = logging.getLogger(__name__)

REPORT_PATH = PROCESSED_DIR / "cleaning_report.json"

def run_sql_files(con: duckdb.DuckDBPyConnection, sql_dir: Path = SQL_DIR) -> None:
    #Execute every numbered .sql file at the top level of sql_dir, in order
    files = sorted(p for p in sql_dir.glob("[0-9][0-9]_*.sql"))
    if not files:
        raise FileNotFoundError(f"No numbered .sql files in {sql_dir}")
    for path in files:
        t0 = time.perf_counter()
        con.execute(path.read_text(encoding="utf-8"))
        logger.info(" ran %-26s (%.1fs)", path.name, time.perf_counter() - t0)

def _scalar(con: duckdb.DuckDBPyConnection, query: str):
    return con.execute(query).fetchone()[0]

def build_report(con: duckdb.DuckDBPyConnection) -> dict:
    #Count rows at each stage and what each rule removed
    q = lambda sql: _scalar(con, sql)

    n_raw = q("SELECT count(*) FROM raw_reviews")
    n_valid = q("""
        SELECT count(*) FROM stg_reviews
        WHERE review_text IS NOT NULL AND rating BETWEEN 1 AND 5
            AND product_id IS NOT NULL
    """)
    n_clean = q("SELECT count(*) FROM reviews_clean")

    report = {
        "rows": {
            "raw_reviews": n_raw,
            "reviews_clean": n_clean,
            "kept_pct": round(100 * n_clean / n_raw, 2) if n_raw else None,
        },
        # A row can break several rules, so these counts can overlap.
        "removed_by_rule": {
            "R1_missing_text": q("SELECT count(*) FROM stg_reviews WHERE review_text IS NULL"),
            "R2_invalid_rating": q("SELECT count(*) FROM stg_reviews WHERE rating IS NULL OR rating NOT BETWEEN 1 AND 5"),
            "R3_missing_product": q("SELECT count(*) FROM stg_reviews WHERE product_id IS NULL"),
            "R4_duplicates": n_valid - n_clean,
        },
        #Values present in the file that TRY_CAST could not convert
        "cast_failures": {
            "rating": q("""
                SELECT count(*) FROM stg_reviews
                WHERE rating IS NULL AND NULLIF(TRIM(_raw_rating), '') IS NOT NULL
            """),
            "submission_time": q("""
                SELECT count(*) FROM stg_reviews
                WHERE submission_date IS NULL AND NULLIF(TRIM(_raw_submission_time), '') IS NOT NULL
            """),
        },
        "integrity": {
            "duplicate_product_ids_in_products": q("""
                SELECT count(*) FROM (
                    SELECT product_id FROM stg_products GROUP BY 1 HAVING count(*) > 1
                )
            """),
            "reviews_without_product_match": q(
                "SELECT count(*) FROM reviews_clean WHERE primary_category IS NULL"
            ),
            "duplicate_review_ids": n_clean - q("SELECT count(DISTINCT review_id) FROM reviews_clean"),
        },
        "rating_distribution": dict(con.execute("""
            SELECT rating, count(*) FROM reviews_clean GROUP BY 1 ORDER BY 1
        """).fetchall()),
        "negative_reviews": q("SELECT count(*) FROM reviews_clean WHERE is_negative"),
        "n_products": q("SELECT count(DISTINCT product_id) FROM reviews_clean"),
        "n_authors": q("SELECT count(DISTINCT author_id) FROM reviews_clean"),
        "date_range": [
            str(v) for v in con.execute(
                "SELECT min(submission_date), max(submission_date) FROM reviews_clean"
            ).fetchone()
        ],
        "text_len_words_quantiles": dict(zip(
            ["p05", "p25", "p50", "p75", "p95"],
            con.execute("""
                SELECT quantile_cont(text_len_words, [0.05, 0.25, 0.5, 0.75, 0.95])
                FROM reviews_clean
            """).fetchone()[0]
        )),
    }
    return report

def main() -> None:
    parser = argparse.ArgumentParser(description="Build staging + clean tables")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    if not args.db.exists():
        raise FileNotFoundError(f"{args.db} not found - run `python -m src.data.ingest` first")

    with duckdb.connect(str(args.db)) as con:
        logger.info("Running SQL transformations:")
        run_sql_files(con)
        report = build_report(con)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    logger.info("Report saved to %s", REPORT_PATH)

if __name__ == "__main__":
    main()