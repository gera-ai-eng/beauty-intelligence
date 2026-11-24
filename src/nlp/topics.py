"""Step 3 - BERTopic on negative reviews, compared with the step-2 factor lexicon.

Corpus and embeddings come from src/nlp/embeddings.py (cached all-MiniLM-L6-v2).
Analysis uses raw HDBSCAN topics (outliers excluded); an outlier-reduced assignment
(every review -> nearest topic) is also saved for the dashboard.
A topic is "covered" by the lexicon if one factor appears in >= 30% of its reviews.

"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from src.config import DB_PATH, SEED
from src.ml.train_baseline import REPORTS_DIR
from src.ml.factors import factor_lists
from src.nlp.embeddings import EMBED_MODEL, get_negative_embeddings

TOPICS_DIR = DB_PATH.parent / "topics"
SUMMARY_PATH = REPORTS_DIR / "topics_summary.json"
COVERED_SHARE = 0.30
N_WORDS = 8


def build_model(min_cluster_size: int) -> BERTopic:
    return BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                        metric="cosine", random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=min_cluster_size, min_samples=10,
                              metric="euclidean", cluster_selection_method="eom",
                              algorithm="kd_tree", n_jobs=-1),
        vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=10),
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
        top_n_words=10,
        calculate_probabilities=False,
        verbose=True,
    )


def topic_table(model: BERTopic, df: pd.DataFrame) -> pd.DataFrame:
    """One row per topic: size, words, factor coverage, rating and category context."""
    in_topic = df[df["topic"] >= 0]
    sizes = in_topic["topic"].value_counts()

    # factor share per topic and lift vs. all negative reviews
    ex = df[["topic", "factors"]].explode("factors").dropna()
    overall = ex["factors"].value_counts() / len(df)
    ex = ex[ex["topic"] >= 0]
    share = (pd.crosstab(ex["topic"], ex["factors"])
             .reindex(sizes.index, fill_value=0)
             .div(sizes, axis=0))
    lift = share.div(overall.reindex(share.columns), axis=1)

    g = in_topic.groupby("topic")
    rows = []
    for t, n in sizes.items():
        dom = share.loc[t].idxmax() if share.loc[t].max() > 0 else None
        top_cat = g.get_group(t)["secondary_category"].value_counts(normalize=True)
        rows.append({
            "topic": int(t),
            "size": int(n),
            "words": ", ".join(w for w, _ in model.get_topic(t)[:N_WORDS]),
            "dominant_factor": dom,
            "dom_share": round(float(share.loc[t].max()), 3),
            "dom_lift": round(float(lift.loc[t, dom]), 2) if dom else None,
            "any_factor": round(float((g.get_group(t)["factors"].str.len() > 0).mean()), 3),
            "covered": bool(share.loc[t].max() >= COVERED_SHARE),
            "mean_rating": round(float(g.get_group(t)["rating"].mean()), 2),
            "share_1star": round(float((g.get_group(t)["rating"] == 1).mean()), 3),
            "top_category": top_cat.index[0],
            "top_category_share": round(float(top_cat.iloc[0]), 3),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-cluster-size", type=int, default=200)
    args = ap.parse_args()

    corpus, emb = get_negative_embeddings()
    docs = corpus["text"].tolist()
    print(f"corpus {len(docs):,} negative reviews | embeddings {emb.shape}")

    model = build_model(args.min_cluster_size)
    t0 = time.perf_counter()
    topics, _ = model.fit_transform(docs, embeddings=emb)
    fit_min = (time.perf_counter() - t0) / 60
    topics = np.asarray(topics)

    # every review -> nearest topic (dashboard use); representations stay those of raw topics
    reduced = np.asarray(model.reduce_outliers(docs, topics, strategy="embeddings", embeddings=emb))

    corpus["topic"], corpus["topic_reduced"] = topics, reduced
    corpus["factors"] = factor_lists(corpus["text"])
    table = topic_table(model, corpus)

    # outputs
    TOPICS_DIR.mkdir(parents=True, exist_ok=True)
    corpus[["review_id", "topic", "topic_reduced"]].to_parquet(TOPICS_DIR / "doc_topics.parquet", index=False)
    table.to_csv(TOPICS_DIR / "topic_table.csv", index=False)
    outlier_share = float((topics == -1).mean())
    summary = {
        "corpus_n": int(len(corpus)),
        "embedding_model": EMBED_MODEL,
        "params": {"umap": "n_neighbors=15, n_components=5, min_dist=0, cosine, seed",
                   "min_cluster_size": args.min_cluster_size, "min_samples": 10,
                   "vectorizer": "1-2 grams, english stopwords, min_df=10",
                   "covered_share": COVERED_SHARE},
        "fit_minutes": round(fit_min, 1),
        "n_topics": int(len(table)),
        "outlier_share": round(outlier_share, 4),
        "covered_topics": int(table["covered"].sum()),
        "covered_reviews_share": round(float(table.loc[table["covered"], "size"].sum() / table["size"].sum()), 4),
        "dominant_factor_counts": table["dominant_factor"].value_counts().to_dict(),
        "topics": table.to_dict(orient="records"),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # console
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(f"\nfit {fit_min:.1f} min | {len(table)} topics | outliers {outlier_share:.1%} | "
          f"covered topics {summary['covered_topics']}/{len(table)} "
          f"({summary['covered_reviews_share']:.1%} of in-topic reviews)")
    cols = ["topic", "size", "words", "dominant_factor", "dom_share", "any_factor", "top_category"]
    print("\nLargest 30 topics:")
    print(table.head(30)[cols].to_string(index=False))
    print(f"\nUncovered topics (no factor >= {COVERED_SHARE:.0%}):")
    print(table.loc[~table["covered"], cols + ["mean_rating"]].to_string(index=False))
    print(f"\nSaved {SUMMARY_PATH.name}, topic_table.csv, doc_topics.parquet")


if __name__ == "__main__":
    main()