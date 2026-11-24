"""Sentence embeddings (all-MiniLM-L6-v2) for the negative-review corpus, with a validated cache.

Corpus: reviews_clean, rating <= 2, >= 5 words, text = title + ". " + body (same as classifiers),
ordered by review_id. Embeddings are L2-normalised (cosine = dot product). Reused in step 4 (RAG).

"""
from __future__ import annotations

import argparse
import json
import time

import duckdb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import DB_PATH, SEED
from src.ml.data import build_text

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMB_DIR = DB_PATH.parent / "embeddings"
EMB_PATH = EMB_DIR / "neg_minilm.npy"
IDS_PATH = EMB_DIR / "neg_minilm_ids.parquet"
META_PATH = EMB_DIR / "neg_minilm_meta.json"

CORPUS_SQL = """
SELECT review_id, product_id, rating, secondary_category, review_title, review_text
FROM reviews_clean
WHERE rating <= 2 AND text_len_words >= 5
ORDER BY review_id
"""


def load_negative_corpus() -> pd.DataFrame:
    """Negative reviews (rating <= 2, >= 5 words) with the model input text in `text`."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(CORPUS_SQL).fetchdf()
    df["text"] = np.asarray(build_text(df, use_title=True))
    return df


def embed_texts(texts: list[str], model_name: str = EMBED_MODEL, batch_size: int = 64,
                show_progress: bool = True) -> np.ndarray:
    """L2-normalised float32 embeddings (sentence-transformers sorts by length internally)."""
    model = SentenceTransformer(model_name, device="cpu")
    return model.encode(
        texts, batch_size=batch_size, show_progress_bar=show_progress,
        normalize_embeddings=True, convert_to_numpy=True,
    ).astype(np.float32)


def get_negative_embeddings(recompute: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Corpus + embeddings, from cache if it matches the current corpus (same ordered review_ids)."""
    corpus = load_negative_corpus()
    if not recompute and EMB_PATH.exists() and IDS_PATH.exists():
        cached_ids = pd.read_parquet(IDS_PATH)["review_id"]
        if len(cached_ids) == len(corpus) and (cached_ids.to_numpy() == corpus["review_id"].to_numpy()).all():
            return corpus, np.load(EMB_PATH)
        raise RuntimeError("Embedding cache does not match the corpus: rerun "
                           "`python -m src.nlp.embeddings` to recompute.")

    t0 = time.perf_counter()
    emb = embed_texts(corpus["text"].tolist())
    minutes = (time.perf_counter() - t0) / 60

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_PATH, emb)
    corpus[["review_id"]].to_parquet(IDS_PATH, index=False)
    META_PATH.write_text(json.dumps({
        "model": EMBED_MODEL, "n": int(len(corpus)), "dim": int(emb.shape[1]),
        "normalized": True, "minutes": round(minutes, 1), "sql": CORPUS_SQL.strip(),
    }, indent=2), encoding="utf-8")
    return corpus, emb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="throughput check on N reviews, no cache")
    ap.add_argument("--recompute", action="store_true", help="ignore and overwrite the cache")
    args = ap.parse_args()

    if args.limit:
        corpus = load_negative_corpus()
        sample = corpus.sample(n=min(args.limit, len(corpus)), random_state=SEED)
        t0 = time.perf_counter()
        emb = embed_texts(sample["text"].tolist())
        rate = len(sample) / (time.perf_counter() - t0)
        print(f"corpus {len(corpus):,} reviews | {rate:.0f} reviews/s -> "
              f"full corpus ~{len(corpus) / rate / 60:.1f} min | shape {emb.shape}, "
              f"norm {np.linalg.norm(emb, axis=1).mean():.3f}")
        return

    t0 = time.perf_counter()
    corpus, emb = get_negative_embeddings(recompute=args.recompute)
    print(f"{len(corpus):,} reviews | embeddings {emb.shape} {emb.dtype} | "
          f"{(time.perf_counter() - t0) / 60:.1f} min | cache: {EMB_PATH}")


if __name__ == "__main__":
    main()