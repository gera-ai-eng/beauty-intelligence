"""Step 3 - Factor lexicon v1 vs v2.

1. Factor statistics on the FULL reviews_clean (natural negative rate), same table as
   step 2: % of reviews, % negative, lift, share of negatives; for v1 and v2.
2. Where v1 skin_reaction matches go in v2 (kept / moved to condition_not_treated / dropped).
3. Lexicon coverage of the 87 BERTopic topics (data/processed/topics/doc_topics.parquet),
   without refitting BERTopic: a topic is covered if one factor reaches 30% of its reviews.
"""
from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH
from src.ml.data import build_text
from src.ml.factors import OUTCOME_FACTORS, tag_factors
from src.ml.train_baseline import REPORTS_DIR

TOPICS_DIR = DB_PATH.parent / "topics"
OUT_PATH = REPORTS_DIR / "lexicon_v2_eval.json"
COVERED_SHARE = 0.30

SQL = """
SELECT review_id, review_title, review_text, rating, is_negative
FROM reviews_clean
ORDER BY review_id
"""

def factor_stats(tags: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    #Step-2 factor table: % reviews, % negative, lift vs base rate, share of all negatives
    y = y.astype(bool)
    base, n_neg = y.mean(), y.sum()
    rows = {}
    for f in tags.columns:
        m = tags[f].to_numpy(dtype=bool)
        neg_rate = y[m].mean() if m.any() else np.nan
        rows[f] = {
            "pct_reviews": m.mean(),
            "pct_neg": neg_rate,
            "lift": neg_rate / base,
            "share_of_negatives": (m & y).sum() / n_neg,
        }
    return pd.DataFrame.from_dict(rows, orient="index")

def negative_coverage(tags: pd.DataFrame, y: np.ndarray) -> float:
    #Share of negative reviews mentioning at least one CAUSE factor (outcomes excluded)
    cause = [c for c in tags.columns if c not in OUTCOME_FACTORS]
    return float(tags.loc[y.astype(bool), cause].any(axis=1).mean())


def skin_reaction_transition(t1: pd.DataFrame, t2: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    #Fate in v2 of the reviews tagged skin_reaction in v1, with their negative rate
    m = t1["skin_reaction"].to_numpy(dtype=bool)
    kept = t2["skin_reaction"].to_numpy(dtype=bool)[m]
    cnt = t2["condition_not_treated"].to_numpy(dtype=bool)[m]
    fate = np.select([kept, cnt], ["kept_skin_reaction", "moved_condition_not_treated"], "dropped")
    df = pd.DataFrame({"fate": fate, "neg": y.astype(bool)[m]})
    out = df.groupby("fate")["neg"].agg(n="size", pct_neg="mean")
    out["share"] = out["n"] / out["n"].sum()
    return out


def topic_coverage(tags: pd.DataFrame, doc_topics: pd.DataFrame) -> pd.DataFrame:
    #Per topic: dominant factor, its share and coverage flag
    sub = tags.reindex(doc_topics["review_id"]).reset_index(drop=True)
    assert not sub.isna().any().any(), "topic corpus review_ids missing from reviews_clean"
    sub = sub.astype(bool)
    sub["topic"] = doc_topics["topic"].to_numpy()
    share = sub[sub["topic"] >= 0].groupby("topic").mean()
    return pd.DataFrame({
        "dominant_factor": share.idxmax(axis=1),
        "dom_share": share.max(axis=1),
        "covered": share.max(axis=1) >= COVERED_SHARE,
    })


def main() -> None:
    t0 =time.perf_counter()
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(SQL).fetchdf()
    text = pd.Series(np.asarray(build_text(df, use_title=True)), index=df["review_id"])
    y = df["is_negative"].to_numpy(dtype=bool)
    print(f"reviews_clean: {len(df):,} reviews, {y.mean():.1%} negative "
          f"({time.perf_counter() - t0:.0f}s)")

    tags = {}
    for v in {1, 2}:
        t1 = time.perf_counter()
        tags[v] = tag_factors(text, handle_negation=True, version=v)
        print(f"v{v} tagged in {(time.perf_counter() - t1) / 60:.1f} min")

    #1. Factor tables
    stats = {v: factor_stats(tags[v], y) for v in (1, 2)}
    table = stats[2].join(stats[1], lsuffix="_v2", rsuffix="_v1", how="outer")
    table = table.sort_values("share_of_negatives_v2", ascending=False)
    coverage = {v: negative_coverage(tags[v], y) for v in (1, 2)}

    #2. Skin_reaction split
    transition = skin_reaction_transition(tags[1], tags[2], y)

    #3. Topic coverage
    doc_topics = pd.read_parquet(TOPICS_DIR / "doc_topics.parquet")
    words = pd.read_csv(TOPICS_DIR / "topic_table.csv").set_index("topic")["words"]
    cov = {v: topic_coverage(tags[v], doc_topics) for v in (1, 2)}
    sizes = doc_topics.loc[doc_topics["topic"] >= 0, "topic"].value_counts()
    topics = cov[1].join(cov[2], lsuffix="_v1", rsuffix="_v2")
    topics["size"] = sizes
    topics["words"] = words.reindex(topics.index)
    gained = topics[~topics["covered_v1"] & topics["covered_v2"]].sort_values("size", ascending=False)
    still = topics[~topics["covered_v2"]].sort_values("size", ascending=False)

    def covered_summary(v: int) -> dict:
        c = topics[f"covered_v{v}"]
        return {"topics": int(c.sum()), "of": int(len(topics)),
                "in_topic_reviews_share": round(float(topics.loc[c, "size"].sum() / topics["size"].sum()), 4)}

    report = {
        "n_reviews": int(len(df)),
        "base_negative_rate": round(float(y.mean()), 4),
        "negatives_with_cause_factor": {f"v{v}": round(coverage[v], 4) for v in (1, 2)},
        "factor_table": table.round(4).replace({np.nan: None}).to_dict(orient="index"),
        "skin_reaction_v1_to_v2": transition.round(4).to_dict(orient="index"),
        "topic_coverage": {f"v{v}": covered_summary(v) for v in (1, 2)},
        "topics_gained": gained[["size", "words", "dominant_factor_v1", "dom_share_v1",
                                 "dominant_factor_v2", "dom_share_v2"]]
        .round(3).reset_index().to_dict(orient="records"),
        "topics_still_uncovered": still[["size", "words", "dominant_factor_v2", "dom_share_v2"]]
        .round(3).reset_index().to_dict(orient="records"),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    #Console
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    pct = lambda s: (s * 100).round(1)
    show = pd.DataFrame({
        "%rev v1": pct(table["pct_reviews_v1"]), "%rev v2": pct(table["pct_reviews_v2"]),
        "%neg v1": pct(table["pct_neg_v1"]), "%neg v2": pct(table["pct_neg_v2"]),
        "lift v1": table["lift_v1"].round(2), "lift v2": table["lift_v2"].round(2),
        "share ned v1": pct(table["share_of_negatives_v1"]),
        "share neg v2": pct(table["share_of_negatives_v2"]),
    })
    print("\nFactor table (full reviews_clean, negation-aware):")
    print(show.to_string())
    print(f"\nNegatives with >= 1 cause factor: v1 {coverage[1]:.1%} -> v2 {coverage[2]:.1%}")
    print("\nv1 skin_reaction matches in v2:")
    print(transition.assign(pct_neg=pct(transition["pct_neg"]), share=pct(transition["share"])).to_string())
    for v in (1, 2):
        s = covered_summary(v)
        print(f"Topic coverage v{v}: {s['topics']}/{s['of']} topics "
              f"({s['in_topic_reviews_share']:.1%} of in-topic reviews)")
    cols = ["size", "dominant_factor_v2", "dom_share_v2", "words"]
    print(f"\nTopics gained by v2 ({len(gained)}):")
    print(gained[cols].round(3).to_string())
    print(f"\nStill uncovered ({len(still)}):")
    print(still[cols].round(3).to_string())
    print(f"\nSaved {OUT_PATH.name} | total {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()