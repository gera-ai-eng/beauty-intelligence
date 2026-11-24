"""Load the modelling sample (train/val/test) from DuckDB for step 2"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH

SPLITS = ("train", "val", "test")
TITLE_SEP = ". "

#Columns loaded for modelling and analysis.
_COLUMNS = [
    "review_id",
    "product_id",
    "brand_name",
    "secondary_category",
    "rating",
    "is_negative",
    "in_bert_subset",
    "review_title",
    "review_text",
    "text_len_words",
]

def build_text(df: pd.DataFrame, use_title: bool = True) -> pd.Series:
    #Model input text: 'title. body' when a title exists, else body only
    body = df["review_text"].fillna("").str.strip()
    if not use_title:
        return body
    title = df["review_title"].fillna("").str.strip()
    combined = np.where(title != "", title + TITLE_SEP + body, body)
    return pd.Series(combined, index=df.index, name="text")


def _load_split(con: duckdb.DuckDBPyConnection, split: str, use_title: bool) -> pd.DataFrame:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}, expected one of {SPLITS}")
    query = f"""
        SELECT {", ".join(_COLUMNS)}
        FROM sample_ml_reviews
        WHERE split = ?
        ORDER BY review_id -- deterministic row order (DuckDB does not guarantee one)
    """
    df = con.execute(query, [split]).df()
    df["text"] = build_text(df, use_title=use_title)
    df["y"] = df["is_negative"].astype(int)
    if (df["text"] == "").any():
        raise ValueError(f"Empty text found in split {split!r}")
    return df

def load_splits(
    use_title: bool = True,
    db_path: str | Path = DB_PATH,
) -> dict[str, pd.DataFrame]:
    #Return {'train': df, 'val': df, 'test': df} with columns text, y + metadata
    with duckdb.connect(str(db_path), read_only=True) as con:
        return {s: _load_split(con, s, use_title) for s in SPLITS}

if __name__ == "__main__":
    splits = load_splits()
    for name, df in splits.items():
        no_title = (df["review_title"].fillna("").str.strip() == "").mean()
        print(
            f"{name:<5} n={len(df):>6}  neg={df['y'].mean():.1%}  "
            f"no_title={no_title:.1%}  median_words={df['text'].str.split().str.len().median():.0f}"
        )
    print("\nExample:\n", splits["train"]["text"].iloc[0][:300])