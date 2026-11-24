"""Load the raw Sephora CSVs into DuckDB"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import duckdb

from src.config import DB_PATH, PRODUCTS_FILE, RAW_DIR, REVIEWS_GLOB

logger = logging.getLogger(__name__)

def connect(db_path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    #Open or create the project DuckDB database file
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))

def _sql_path(path: Path) -> str:
    #Format a path for a DuckDB string literal
    return path.as_posix().replace("'", "''")

def ingest_reviews(con: duckdb.DuckDBPyConnection, raw_dir: Path = RAW_DIR) -> int:
    #Concatenate all review CSVs into the 'raw_reviews' table
    files = sorted(raw_dir.glob(REVIEWS_GLOB))
    if not files:
        raise FileNotFoundError(f"No file matching {REVIEWS_GLOB} in {raw_dir}")
    logger.info("Found %d review files: %s", len(files), [f.name for f in files])

    pattern = _sql_path(raw_dir / REVIEWS_GLOB)
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_reviews AS
        SELECT *
        FROM read_csv(
            '{pattern}',
            header = true,
            all_varchar = true,
            union_by_name = true,
            filename = true
        )
    """)
    per_file = con.execute("""
        SELECT regexp_extract(filename, '[^/\\\\]+$') AS file, count(*) AS n
        FROM raw_reviews GROUP BY 1 ORDER BY 1 
    """).fetchall()
    for file, n in per_file:
        logger.info(" %-28s %9d rows", file, n)

    return con.execute("SELECT count(*) FROM raw_reviews").fetchone()[0]

def ingest_products(con : duckdb.DuckDBPyConnection, raw_dir: Path = RAW_DIR) -> int:
    #Load product_info.csv into the 'raw_products' table
    path = raw_dir / PRODUCTS_FILE
    if not path.exists():
        raise FileNotFoundError(path)

    con.execute(f"""
        CREATE OR REPLACE TABLE raw_products AS
        SELECT * FROM read_csv('{_sql_path(path)}', header = true, all_varchar = true)
    """)
    return con.execute("SELECT count(*) FROM raw_products").fetchone()[0]

def main() -> None:
    parser = argparse.ArgumentParser(description="Load raw CSVs into DuckDB")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    start = time.perf_counter()

    with connect(args.db) as con:
        n_reviews = ingest_reviews(con, args.raw_dir)
        n_products = ingest_products(con, args.raw_dir)
        columns = [row[0] for row in con.execute("DESCRIBE raw_reviews").fetchall()]

    logger.info("raw_reviews : %d rows", n_reviews)
    logger.info("raw_products: %d rows", n_products)
    logger.info("raw_reviews columns: %s", columns)
    logger.info("Done in %.1fs -> %s", time.perf_counter() - start, args.db)


if __name__ == "__main__":
    main()