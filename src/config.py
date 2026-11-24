"""Central project paths and constants.

Every script imports paths from here, so nothing is hard-coded twice
and the code works the same on Windows, Linux or inside Docker.
"""
from pathlib import Path

# Repo root = two levels above this file (src/config.py -> repo/)
ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"

DB_PATH = PROCESSED_DIR / "beauty.duckdb"

REVIEWS_GLOB = "reviews_*.csv"      # the 5 review files from Kaggle
PRODUCTS_FILE = "product_info.csv"

SEED = 42  # used by every random operation (sampling, splits)