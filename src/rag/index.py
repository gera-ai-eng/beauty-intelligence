"""Build the persistent ChromaDB index of reviews for RAG.

Corpus (reviews_clean, >= 5 words), one review = one document:
- all negative reviews (rating <= 2): embeddings reused from the validated
  cache of src.nlp.embeddings (113,931);
- all 3-star reviews: mixed opinions, often nuanced complaints;
- up to POS_PER_PRODUCT positive reviews (rating >= 4) per product, picked
  deterministically by md5(review_id), so the assistant can answer "what do
  people like?" and does not invent complaints where there are none.

The 3-star + positive part ("extra") is embedded once and cached next to the
negative cache, with the same validation rule (same ordered review_ids). Input
text, model and normalisation are identical to the negative cache, so all
vectors live in the same space.

Metadata per document: product_id, product_name, brand, category
(secondary_category), rating, polarity, year, date (YYYYMMDD int), one boolean
per lexicon-v2 factor (f_<name>), n_factors, topic / topic_reduced (BERTopic on
negatives; -1 = outlier, -2 = not in the topic corpus).

Chroma anonymized telemetry is disabled: nothing leaves the machine."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import chromadb
import duckdb
import numpy as np
import pandas as pd
from chromadb.config import Settings

from src.config import DB_PATH, SEED
from src.ml.data import build_text
from src.ml.factors import tag_factors
from src.nlp.embeddings import EMB_DIR, EMBED_MODEL, embed_texts, get_negative_embeddings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "rag_index.json"
CHROMA_DIR = DB_PATH.parent / "chroma"
TOPICS_PATH = DB_PATH.parent / "topics" / "doc_topics.parquet"

COLLECTION = "reviews_minilm"
SMOKE_COLLECTION = "reviews_minilm_smoke"
POS_PER_PRODUCT = 20
BATCH = 4000
NOT_IN_TOPIC_CORPUS = -2
LEXICON_VERSION = 2

EXTRA_EMB_PATH = EMB_DIR / "extra_minilm.npy"
EXTRA_IDS_PATH = EMB_DIR / "extra_minilm_ids.parquet"
EXTRA_META_PATH = EMB_DIR / "extra_minilm_meta.json"

CORPUS_SQL = f"""
WITH base AS (
    SELECT r.review_id, r.product_id, r.product_name, r.brand_name, r.secondary_category,
           r.rating, r.submission_date, r.review_title, r.review_text, c.is_canonical
    FROM reviews_clean r
    JOIN review_canonical c USING (review_id)
    WHERE r.text_len_words >= 5
),
pos AS (
    SELECT review_id,
           row_number() OVER (PARTITION BY product_id ORDER BY md5(review_id)) AS rn
    FROM base
    WHERE rating >= 4
)
SELECT b.*
FROM base b
LEFT JOIN pos p USING (review_id)
WHERE b.rating <= 3 OR p.rn <= {POS_PER_PRODUCT}
ORDER BY b.review_id
"""


def load_corpus() -> pd.DataFrame:
    #RAG corpus ordered by review_id, with the model input text in `text`
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(CORPUS_SQL).fetchdf()
    df["text"] = np.asarray(build_text(df, use_title=True))
    return df.reset_index(drop=True)


def polarity(rating: pd.Series) -> np.ndarray:
    #Map ratings to 'negative' (<= 2), 'neutral' (3) or 'positive' (>=4)
    r = rating.to_numpy()
    return np.select([r <= 2, r == 3], ["negative", "neutral"], default="positive")


def get_extra_embeddings(extra: pd.DataFrame, recompute: bool = False) -> np.ndarray:
    #Embeddings of the non-negative part, from cache if it has the same ordered review_ids
    ids = extra["review_id"].to_numpy()
    if not recompute and EXTRA_EMB_PATH.exists() and EXTRA_IDS_PATH.exists():
        cached = pd.read_parquet(EXTRA_IDS_PATH)["review_id"].to_numpy()
        if len(cached) == len(ids) and (cached == ids).all():
            return np.load(EXTRA_EMB_PATH)
        raise RuntimeError("Extra embedding cache does not match the corpus: "
                           "rerun with --recompute")
    
    print(f"embedding {len(extra):,} non-negative reviews (one-off, cached)...")
    t0 = time.perf_counter()
    emb = embed_texts(extra["text"].tolist())
    minutes = (time.perf_counter() - t0) / 60

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EXTRA_EMB_PATH, emb)
    extra[["review_id"]].to_parquet(EXTRA_IDS_PATH, index=False)
    EXTRA_META_PATH.write_text(json.dumps({
        "model": EMBED_MODEL, "n": int(len(extra)), "dim": int(emb.shape[1]),
        "normalized": True, "minutes": round(minutes, 1),
        "selection": f"rating = 3, or rating >= 4 capped at {POS_PER_PRODUCT}/product "
                     "by md5(review_id); >= 5 words",
    }, indent=2), encoding="utf-8")
    return emb


def corpus_embeddings(corpus: pd.DataFrame, recompute: bool = False) -> np.ndarray:
    #Embeddings aligned row by row with `corpus` (negative cache + extra cache)
    neg_corpus, neg_emb = get_negative_embeddings()
    n_neg = int((corpus["rating"] <= 2).sum())
    if n_neg != len(neg_corpus):
        raise RuntimeError(f"Negative part mismatch: corpus {n_neg:,} vs cache {len(neg_corpus):,}.")

    extra = corpus[corpus["rating"] >= 3]
    extra_emb = get_extra_embeddings(extra, recompute=recompute)

    all_ids = pd.Index(np.concatenate([neg_corpus["review_id"].to_numpy(),
                                       extra["review_id"].to_numpy()]))
    pos = all_ids.get_indexer(corpus["review_id"])
    if (pos < 0).any():
        raise RuntimeError(f"{int((pos < 0).sum())} corpus reviews have no embedding")
    return np.vstack([neg_emb, extra_emb])[pos]


def build_metadata(corpus: pd.DataFrame) -> pd.DataFrame:
    #One row of Chroma-compatible metadata (str / int / bool only) per corpus row
    factors = tag_factors(corpus["text"], handle_negation=True, version=LEXICON_VERSION)
    factor_cols = [f"f_{c}" for c in factors.columns]

    topics = pd.read_parquet(TOPICS_PATH, columns=["review_id", "topic", "topic_reduced"])
    joined = corpus[["review_id"]].merge(topics, on="review_id", how="left")
    date = pd.to_datetime(corpus["submission_date"])

    meta = pd.DataFrame({
        "product_id": corpus["product_id"].astype(str).to_numpy(),
        "product_name": corpus["product_name"].fillna("").astype(str).to_numpy(),
        "brand": corpus["brand_name"].fillna("").astype(str).to_numpy(),
        "category": corpus["secondary_category"].fillna("Unknown").astype(str).to_numpy(),
        "rating": corpus["rating"].astype(int).to_numpy(),
        "polarity": polarity(corpus["rating"]),
        "is_canonical": corpus["is_canonical"].astype(bool).to_numpy(),
        "year": date.dt.year.astype(int).to_numpy(),
        "date": (date.dt.year * 10000 + date.dt.month * 100 + date.dt.day).astype(int).to_numpy(),
        "topic": joined["topic"].fillna(NOT_IN_TOPIC_CORPUS).astype(int).to_numpy(),
        "topic_reduced": joined["topic_reduced"].fillna(NOT_IN_TOPIC_CORPUS).astype(int).to_numpy(),
    })
    fac = pd.DataFrame(factors.to_numpy(dtype=bool), columns=factor_cols)
    meta = pd.concat([meta, fac], axis=1)
    meta["n_factors"] = fac.sum(axis=1).astype(int)
    return meta


def get_client() -> chromadb.ClientAPI:
    #Persistent local chroma client cith telemetry disabled
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR),
                                     settings=Settings(anonymized_telemetry=False))


def write_collection(client, name:str, corpus: pd.DataFrame, emb: np.ndarray,
                     meta: pd.DataFrame, rebuild: bool):
    #Upsert documents in batches, batches already fully present are skipped (resume)
    if rebuild and name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
        print(f"dropped collection {name}")

    col = client.get_or_create_collection(
        name=name,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embed_model": EMBED_MODEL, "lexicon_version": LEXICON_VERSION,
                  "pos_per_product": POS_PER_PRODUCT},
    )

    n, added, skipped = len(corpus), 0, 0
    t0 = time.perf_counter()
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        ids = corpus["review_id"].iloc[start:end].tolist()
        if len(col.get(ids=ids, include=[])["ids"]) == len(ids):
            skipped += len(ids)
            continue
        col.upsert(
            ids=ids,
            embeddings=emb[start:end],
            documents=corpus["text"].iloc[start:end].tolist(),
            metadatas=meta.iloc[start:end].to_dict("records"),
        )
        added += len(ids)
        print(f"  {end:>7,}/{n:,}  ({time.perf_counter() - t0:.0f} s)")
    print(f"collection {name}: {col.count():,} docs (added {added:,}, skipped {skipped:,})")
    return col


def smoke_query(col) -> None:
    #Print the top 3 negative hits for a fixed query (visual sanity check)
    q = embed_texts(["this product broke me out and irritated my skin"], show_progress=False)
    res = col.query(query_embeddings=q, n_results=3, where={"polarity": "negative"},
                    include=["documents", "metadatas", "distances"])
    print("\nsmoke query (negative only):")
    for doc, md, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"  d={dist:.3f} | {md['rating']}* | {md['brand']} | {doc[:110]!r}")


def sync_canonical(corpus: pd.DataFrame) -> None:
    """Add or refresh the `is_canonical` metadata key in place, without re-embedding.

    Chroma merges metadata on update; this is verified on the first batch
    (aborts if other keys were lost).
    """
    col = get_client().get_collection(COLLECTION)
    ids = corpus["review_id"].tolist()
    flags = corpus["is_canonical"].astype(bool).tolist()
    before = col.get(ids=[ids[0]], include=["metadatas"])["metadatas"][0]
    for start in range(0, len(ids), BATCH):
        end = min(start + BATCH, len(ids))
        col.update(ids=ids[start:end],
                   metadatas=[{"is_canonical": f} for f in flags[start:end]])
        if start == 0:
            after = col.get(ids=[ids[0]], include=["metadatas"])["metadatas"][0]
            lost = set(before) - set(after)
            if lost:
                raise RuntimeError(f"update replaced metadata (lost {sorted(lost)}): "
                                   "rebuild with --rebuild")
        print(f"  {end:>7,}/{len(ids):,}")
    print(f"is_canonical synced: {sum(flags):,} canonical / {len(flags):,} docs")


def main() -> None:
    #Load corpus, align embeddings, build metadata, write Chroma, report
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke test on N random reviews (separate collection, no cache)")
    ap.add_argument("--rebuild", action="store_true", help="drop the collection first")
    ap.add_argument("--recompute", action="store_true", help="recompute the extra embedding cache")
    ap.add_argument("--sync-canonical", action="store_true", help="only refresh is_canonical metadata")
    args = ap.parse_args()

    t0 = time.perf_counter()
    corpus = load_corpus()
    print(f"corpus {len(corpus):,} reviews | "
          + " | ".join(f"{k} {v:,}" for k, v in pd.Series(polarity(corpus['rating'])).value_counts().items()))

    if args.sync_canonical:
        sync_canonical(corpus)
        return

    if args.limit:
        corpus = (corpus.sample(n=min(args.limit, len(corpus)), random_state=SEED)
                        .sort_values("review_id").reset_index(drop=True))
        emb = embed_texts(corpus["text"].tolist())
        name, rebuild = SMOKE_COLLECTION, True
    else:
        emb = corpus_embeddings(corpus, recompute=args.recompute)
        name, rebuild = COLLECTION, args.rebuild

    meta = build_metadata(corpus)
    if not (len(corpus) == len(meta) == emb.shape[0]):
        raise RuntimeError("corpus / metadata / embeddings length mismatch")

    col = write_collection(get_client(), name, corpus, emb, meta, rebuild)
    smoke_query(col)
    minutes = (time.perf_counter() - t0) / 60
    print(f"\ndone in {minutes:.1f} min")

    if args.limit:
        return
    factor_cols = [c for c in meta.columns if c.startswith("f_")]
    report = {
        "collection": COLLECTION,
        "chromadb_version": chromadb.__version__,
        "embed_model": EMBED_MODEL,
        "lexicon_version": LEXICON_VERSION,
        "pos_per_product": POS_PER_PRODUCT,
        "n_docs": int(col.count()),
        "by_polarity": {k: int(v) for k, v in meta["polarity"].value_counts().items()},
        "n_products": int(meta["product_id"].nunique()),
        "n_brands": int(meta["brand"].nunique()),
        "share_with_factor": {
            pol: round(float((g["n_factors"] > 0).mean()), 3) for pol, g in meta.groupby("polarity")
        },
        "factor_share": {c[2:]: round(float(meta[c].mean()), 4) for c in factor_cols},
        "minutes": round(minutes, 1),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report -> {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()