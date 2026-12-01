"""Tag every review (>= 5 words) with lexicon v2 factors and store the flags in DuckDB.

Creates table ``review_factors`` in data/processed/beauty.duckdb:
review_id, one boolean column ``f_<factor>`` per lexicon v2 factor, and
``n_cause_factors`` (number of factors excluding outcome factors such as
return_intent).

All ratings are tagged (negatives, 3 stars, positives): the priority score
needs positives for the excess share and all ratings for the rating impact.
Non-canonical copies are kept; cross-product aggregates filter them later by
joining ``review_canonical``.

The text is built exactly as for the RAG index (``build_text``, title + body).
"""
from __future__ import annotations

import argparse
import time

import duckdb
import pandas as pd

from src.config import DB_PATH
from src.ml.data import build_text
from src.ml.factors import tag_factors

LEXICON_VERSION = 2
OUTCOME_FACTORS = ("return_intent",)
TABLE = "review_factors"
MIN_WORDS = 5

QUERY = f"""
SELECT review_id, review_title, review_text, rating
FROM reviews_clean
WHERE text_len_words >= {MIN_WORDS}
ORDER BY review_id
"""

def load_reviews(con: duckdb.DuckDBPyConnection, limit: int | None = None) -> pd.DataFrame:
    #Return review_id, title, text and rating of every review with >= MIN_WORDS words
    sql = QUERY + (f" LIMIT {int(limit)}" if limit else "")
    return con.execute(sql).df()


def tag_in_chunks(df: pd.DataFrame, chunk_size: int) -> pd.DataFrame:
    #Tag lexicon v2 factors chunk by chunk; return boolean f_<factor> columns aligned on df.index
    parts = []
    t0 = time.perf_counter()
    for start in range(0, len(df), chunk_size):
        chunk = df.iloc[start:start + chunk_size]
        text = build_text(chunk, use_title=True)
        parts.append(tag_factors(text, handle_negation=True, version=LEXICON_VERSION))
        done = min(start + chunk_size, len(df))
        print(f"  {done:>9,} / {len(df):,} tagged ({time.perf_counter() - t0:.0f} s)", flush=True)
    flags = pd.concat(parts).astype(bool)
    flags.columns = [f"f_{c}" for c in flags.columns]
    return flags


def build_frame(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    #Assemble the table rows: review_id + factor flags + n_cause_factors
    if len(flags) != len(df) or not flags.index.equals(df.index):
        raise ValueError("factor flags are not aligned on the reviews")
    cause_cols = [c for c in flags.columns if c.removeprefix("f_") not in OUTCOME_FACTORS]
    out = pd.concat([df[["review_id"]], flags], axis=1)
    out["n_cause_factors"] = flags[cause_cols].sum(axis=1).astype("int16")
    return out


def summarise(df: pd.DataFrame, frame: pd.DataFrame) -> None:
    #Print coverage by polarity and the factor shares among negatives (sanity check)
    polarity = pd.cut(df["rating"], bins=[0, 2, 3, 5], labels=["neg", "3star", "pos"])
    has_cause = frame["n_cause_factors"] > 0
    print("\nShare with >= 1 cause factor (step 3 reference on negatives: 81.4%)")
    for name, grp in has_cause.groupby(polarity, observed=True):
        print(f"  {name:<6} {grp.mean():6.1%}  (n = {len(grp):,})")

    factor_cols = [c for c in frame.columns if c.startswith("f_")]
    neg = frame.loc[polarity == "neg", factor_cols].mean().sort_values(ascending=False)
    print("\nFactor shares among negatives")
    for col, share in neg.items():
        print(f"  {col.removeprefix('f_'):<24} {share:6.1%}")


def write_table(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    #Create or replace the review_factors table; return its row count
    con.register("frame_view", frame)
    con.execute(f"CREATE OR REPLACE TABLE {TABLE} AS SELECT * FROM frame_view")
    con.unregister("frame_view")
    return con.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0]


def main() -> None:
    #CLI entry point
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None,
                        help="dry run on the first N reviews (read-only, no table written)")
    parser.add_argument("--chunk", type=int, default=100_000, help="reviews per tagging chunk")
    args = parser.parse_args()

    dry_run = args.limit is not None
    try:
        con = duckdb.connect(str(DB_PATH), read_only=dry_run)
    except duckdb.IOException as exc:
        raise SystemExit(f"Cannot open the database ({type(exc).__name__}): is the API running?")

    try:
        t0 = time.perf_counter()
        df = load_reviews(con, args.limit)
        print(f"Loaded {len(df):,} reviews (>= {MIN_WORDS} words) in {time.perf_counter() - t0:.1f} s")
    
        frame = build_frame(df, tag_in_chunks(df, args.chunk))
        summarise(df, frame)
    
        if dry_run:
            print("\nDry run (--limit): table not written.")
        else:
            n = write_table(con, frame)
            print(f"\nTable {TABLE}: {n:,} rows, {frame.shape[1]} columns "
                  f"(total {time.perf_counter() - t0:.0f} s)")
    finally:
        con.close()


if __name__ == "__main__":
    main()