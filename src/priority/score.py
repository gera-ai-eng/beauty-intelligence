"""Heuristic priority score per (scope, factor) -> DuckDB table ``priority_scores``.

For every scope (global, category, brand, product) and every lexicon v2 factor:

    score = excess_lb * frequency * severity * max(impact, 0)

- excess_lb = max(wilson_lb(k_neg / n_neg) - share_pos, 0): complaint RATE,
  specific to negatives (a factor is a topic mention, not a complaint).
  share_pos = 0 when the scope has fewer than MIN_POS positives (step-4 rule).
- frequency = ln(1 + k_neg): complaint VOLUME (log so big brands do not crush all).
- severity = P(1 star | negative, factor) / P(1 star | negative), global, per factor.
- impact = mean rating without the factor - mean rating with it, inside the scope
  (all ratings), shrunk toward the global impact of the factor with weight SHRINK_M.

Scored only when k_neg >= MIN_K; outcome factors (return_intent) keep their
stats but get no score. Global / category / brand use canonical reviews only
(cross-product aggregates); product uses all displayed reviews.

The score is heuristic and only meant for ranking; every component is stored so
the UI can explain a rank"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH
from src.priority.factors_table import LEXICON_VERSION, OUTCOME_FACTORS
from src.priority.factors_table import TABLE as FACTORS_TABLE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "priority_summary.json"
TABLE = "priority_scores"

SHRINK_M = 30
MIN_K = 10
MIN_POS = 10
Z = 1.96

LEVELS = {
    "global": ("'all'", True),
    "category": ("secondary_category", True),
    "brand": ("brand_name", True),
    "product": ("product_id", False),
}
"""level -> (scope key expression, canonical reviews only)"""

AGG_SQL = """
WITH base AS (
    SELECT r.product_id, r.brand_name, r.secondary_category, r.rating,
           f.* EXCLUDE (review_id, n_cause_factors)
    FROM {factors} f
    JOIN reviews_clean r USING (review_id)
    JOIN review_canonical c USING (review_id)
    {where}
),
long AS (
    UNPIVOT base ON COLUMNS('^f_') INTO NAME factor VALUE present
)
SELECT CAST({key} AS VARCHAR)                                   AS scope_id,
       regexp_replace(factor, '^f_', '')                        AS factor,
       count(*)                                                 AS n_all,
       count(*) FILTER (WHERE rating <= 2)                      AS n_neg,
       count(*) FILTER (WHERE rating >= 4)                      AS n_pos,
       count(*) FILTER (WHERE rating = 1)                       AS n_1star,
       CAST(sum(rating) AS DOUBLE)                              AS sum_rating,
       count(*) FILTER (WHERE present)                          AS n_f,
       count(*) FILTER (WHERE present AND rating <= 2)          AS k_neg,
       count(*) FILTER (WHERE present AND rating >= 4)          AS k_pos,
       count(*) FILTER (WHERE present AND rating = 1)           AS k_neg_1star,
       CAST(coalesce(sum(rating) FILTER (WHERE present), 0) AS DOUBLE) AS sum_rating_f
FROM long
GROUP BY ALL
"""

PRODUCTS_SQL = """
SELECT product_id,
       any_value(product_name)       AS product_name,
       any_value(brand_name)         AS brand_name,
       any_value(secondary_category) AS category
FROM reviews_clean
GROUP BY product_id
"""

OUT_COLS = [
    "level", "scope_id", "scope_name", "brand", "category", "factor", "is_outcome",
    "n_all", "n_neg", "n_pos", "n_f", "k_neg", "k_pos",
    "rate", "rate_lb", "share_pos", "pos_baseline", "excess_lb", "frequency",
    "severity", "delta", "delta_global", "impact", "score", "rank",
    "rate_parent", "over_index",
]

def safe_div(a, b) -> np.ndarray:
    #Element-wise a/b, NaN where b == 0
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def wilson_lower(k, n, z: float = Z) -> np.ndarray:
    #Lower bound of the Wilson score interval for k successes out of n (NaN if n == 0)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        z2 = z * z
        centre = p + z2 / (2 * n)
        margin = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
        lb = (centre - margin) / (1 + z2 / n)
    return np.where(n > 0, np.clip(lb, 0.0, 1.0), np.nan)


def aggregate(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    #Run the per-level aggregation; one row per (level, scope_id, factor)
    frames = []
    for level, (key, canonical) in LEVELS.items():
        t0 = time.perf_counter()
        sql = AGG_SQL.format(factors=FACTORS_TABLE, key=key,
                             where="WHERE c.is_canonical" if canonical else "")
        df = con.execute(sql).df()
        df.insert(0, "level", level)
        frames.append(df)
        print(f"  {level:<9} {df['scope_id'].nunique():>5,} scopes  ({time.perf_counter() - t0:.1f} s)")
    return pd.concat(frames, ignore_index=True)


def mean_rating_delta(df: pd.DataFrame) -> np.ndarray:
    #Mean rating without the factor minus mean rating with it (NaN if undefined)
    mean_with = safe_div(df["sum_rating_f"], df["n_f"])
    mean_without = safe_div(df["sum_rating"] - df["sum_rating_f"], df["n_all"] - df["n_f"])
    return mean_without - mean_with


def compute_scores(agg: pd.DataFrame) -> pd.DataFrame:
    #Add the score components, the score and the within-scope rank
    df = agg.copy()
    glob = df[df["level"] == "global"].set_index("factor")
    if glob.empty:
        raise ValueError("global level missing: severity and impact prior need it")

    severity = pd.Series(safe_div(glob["k_neg_1star"], glob["k_neg"])
                         / safe_div(glob["n_1star"], glob["n_neg"]), index=glob.index)
    delta_global = pd.Series(mean_rating_delta(glob), index=glob.index)

    df["is_outcome"] = df["factor"].isin(OUTCOME_FACTORS)
    df["rate"] = safe_div(df["k_neg"], df["n_neg"])
    df["rate_lb"] = wilson_lower(df["k_neg"], df["n_neg"])
    df["pos_baseline"] = df["n_pos"] >= MIN_POS
    df["share_pos"] = np.where(df["pos_baseline"], safe_div(df["k_pos"], df["n_pos"]), 0.0)
    df["excess_lb"] = np.clip(df["rate_lb"] - df["share_pos"], 0.0, None)
    df["frequency"] = np.log1p(df["k_neg"])
    df["severity"] = df["factor"].map(severity)

    df["delta"] = mean_rating_delta(df)
    df["delta_global"] = df["factor"].map(delta_global)
    delta_filled = df["delta"].fillna(df["delta_global"])
    df["impact"] = (df["n_f"] * delta_filled + SHRINK_M * df["delta_global"]) / (df["n_f"] + SHRINK_M)

    eligible = (df["k_neg"] >= MIN_K) & ~df["is_outcome"]
    raw = df["excess_lb"] * df["frequency"] * df["severity"] * np.clip(df["impact"], 0.0, None)
    df["score"] = raw.where(eligible)
    df["rank"] = (df.groupby(["level", "scope_id"])["score"]
                    .rank(ascending=False, method="first").astype("Int64"))
    return df

def add_names(df: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    #Add display columns scope_name, brand, category (product names from the catalog)
    prod = products.set_index("product_id")
    level = df["level"]
    is_prod = level == "product"
    df["scope_name"] = df["scope_id"].map(prod["product_name"]).where(is_prod, df["scope_id"])
    df["brand"] = df["scope_id"].map(prod["brand_name"]).where(
        is_prod, df["scope_id"].where(level == "brand"))
    df["category"] = df["scope_id"].map(prod["category"]).where(
        is_prod, df["scope_id"].where(level == "category"))
    return df


def add_parent(df: pd.DataFrame) -> pd.DataFrame:
    """Add rate_parent and over_index = rate_lb / rate_parent.

    Parent of category and brand = global; parent of product = its category
    (canonical rates, while product rates use all displayed reviews). over_index > 1
    means the factor is clearly over-represented in the scope versus its parent;
    the Wilson lower bound keeps tiny scopes from showing huge ratios by chance"""
    glob = df.loc[df["level"] == "global"].set_index("factor")["rate"]
    cat = df.loc[df["level"] == "category"].set_index(["scope_id", "factor"])["rate"]

    parent = pd.Series(np.nan, index=df.index)
    to_global = df["level"].isin(["category", "brand"])
    parent[to_global] = df.loc[to_global, "factor"].map(glob)
    is_prod = df["level"] == "product"
    keys = pd.MultiIndex.from_arrays([df.loc[is_prod, "category"], df.loc[is_prod, "factor"]])
    parent[is_prod] = cat.reindex(keys).to_numpy()

    df["rate_parent"] = parent
    df["over_index"] = safe_div(df["rate_lb"], parent)
    return df


def fmt(x: float) -> str:
    #Float format for console tables
    return f"{x:.3f}"


def print_summary(s: pd.DataFrame) -> None:
    #Print the global ranking, top factors per category and top brand / product issues
    pd.set_option("display.width", 180)
    pd.set_option("display.max_colwidth", 40)

    g = s[s["level"] == "global"].sort_values("score", ascending=False, na_position="last")
    print(f"\nGlobal factor ranking (canonical, n_all = {int(g['n_all'].iloc[0]):,}, "
          f"n_neg = {int(g['n_neg'].iloc[0]):,})")
    print(g[["factor", "k_neg", "rate", "share_pos", "excess_lb", "severity", "impact", "score"]]
          .to_string(index=False, float_format=fmt))

    print("\nTop 3 factors per category")
    cat = s[(s["level"] == "category") & (s["rank"] <= 3)].sort_values(["scope_id", "rank"])
    for name, grp in cat.groupby("scope_id"):
        tops = ", ".join(f"{r.factor} ({r.score:.2f})" for r in grp.itertuples())
        print(f"  {name:<28} {tops}")
    unscored = sorted(set(s.loc[s["level"] == "category", "scope_id"]) - set(cat["scope_id"]))
    for name in unscored:
        n_neg = int(s.loc[(s["level"] == "category") & (s["scope_id"] == name), "n_neg"].iloc[0])
        print(f"  {name:<28} no factor with k_neg >= {MIN_K} (n_neg = {n_neg})")

    cols = ["scope_name", "brand", "factor", "n_neg", "k_neg", "rate", "excess_lb",
            "impact", "score", "over_index"]
    for level in ("brand", "product"):
        top = s[s["level"] == level].nlargest(10, "score")
        print(f"\nTop 10 {level} x factor (score)")
        print(top[cols].to_string(index=False, float_format=fmt))

    spec = s[(s["level"] == "product") & s["score"].notna()].nlargest(10, "over_index")
    print("\nTop 10 product x factor (over_index vs category, scored rows only)")
    print(spec[cols + ["rate_parent"]].to_string(index=False, float_format=fmt))


def records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    #JSON-safe records (NaN -> null, numpy types -> Python)
    return json.loads(df[cols].to_json(orient="records", double_precision=4))


def build_report(s: pd.DataFrame, elapsed: float) -> dict:
    #Small JSON summaru for reports/ (no local paths)
    cols = ["scope_name", "brand", "category", "factor", "n_neg", "k_neg", "rate",
            "share_pos", "excess_lb", "severity", "impact", "score", "rate_parent", "over_index"]
    g = s[s["level"] == "global"].sort_values("score", ascending=False, na_position="last")
    cat = s[(s["level"] == "category") & (s["rank"] <= 3)].sort_values(["scope_id", "rank"])
    return {
        "formula": "score = max(wilson_lb(k_neg/n_neg) - share_pos, 0) * ln(1 + k_neg) "
                   "* severity_factor * max(impact_shrunk, 0)",
        "params": {"shrink_m": SHRINK_M, "min_k_neg": MIN_K, "min_pos_baseline": MIN_POS,
                   "wilson_z": Z, "lexicon_version": LEXICON_VERSION,
                   "outcome_factors_unscored": list(OUTCOME_FACTORS)},
        "reviews": {"global/category/brand": "canonical, >= 5 words",
                    "product": "all displayed, >= 5 words"},
        "rows": {k: int(v) for k, v in s.groupby("level").size().items()},
        "scored_rows": {k: int(v) for k, v in s.dropna(subset=["score"]).groupby("level").size().items()},
        "global": records(g, ["factor", "is_outcome", "k_neg", "rate", "share_pos",
                              "excess_lb", "severity", "delta", "impact", "score"]),
        "category_top3": {name: grp["factor"].tolist() for name, grp in cat.groupby("scope_id")},
        "top_brand_factor": records(s[s["level"] == "brand"].nlargest(10, "score"), cols),
        "top_product_factor": records(s[s["level"] == "product"].nlargest(10, "score"), cols),
        "runtime_s": round(elapsed, 1),
    }


def write_table(con: duckdb.DuckDBPyConnection, s: pd.DataFrame) -> int:
    #Create or replace the priority_scores table; return its row count
    con.register("scores_view", s)
    con.execute(f"CREATE OR REPLACE TABLE {TABLE} AS SELECT * FROM scores_view")
    con.unregister("scores_view")
    return con.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0]


def main() -> None:
    #CLI entry point
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="read-only: compute and print, write nothing")
    args = parser.parse_args()

    try:
        con = duckdb.connect(str(DB_PATH), read_only=args.dry_run)
    except duckdb.IOException as exc:
        raise SystemExit(f"Cannot open the database ({type(exc).__name__}): is the API running?")

    try:
        t0 = time.perf_counter()
        print("Aggregating")
        scores = add_names(compute_scores(aggregate(con)), con.execute(PRODUCTS_SQL).df())
        scores = add_parent(scores)[OUT_COLS]
        print_summary(scores)
        elapsed = time.perf_counter() - t0

        if args.dry_run:
            print(f"\nDry run: nothing written ({elapsed:.0f} s).")
            return
        n = write_table(con, scores)
        REPORT_PATH.write_text(json.dumps(build_report(scores, elapsed), indent=2), encoding="utf-8")
        print(f"\nTable {TABLE}: {n:,} rows. Report: {REPORT_PATH.relative_to(PROJECT_ROOT)} "
              f"({elapsed:.0f} s)")
    finally:
        con.close()


if __name__ == "__main__":
    main()