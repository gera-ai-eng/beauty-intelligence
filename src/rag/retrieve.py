"""Semantic retrieval over the ChromaDB review index, with metadata filters and MMR.

`Retriever` loads the MiniLM encoder and the collection once (API-friendly),
embeds the query exactly like the index (L2-normalised MiniLM) and queries
Chroma with an optional metadata filter built from `Filters`.

Lexicon factors flag a TOPIC, not a complaint (40% of positive reviews carry
at least one factor, e.g. praised scent): to retrieve complaints, combine
factors with `polarity`.

Optional MMR (Maximal Marginal Relevance) re-ranks `fetch_k` candidates to
return `k` reviews that are relevant AND diverse, so a "main complaints"
question is not answered from ten paraphrases of the same issue."""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field, replace

import numpy as np
from sentence_transformers import SentenceTransformer

from src.nlp.embeddings import EMBED_MODEL
from src.rag.index import COLLECTION, get_client

POLARITIES = ("negative", "neutral", "positive")
MIN_POS_FOR_CONTRAST = 10

@dataclass(frozen=True)
class Filters:
    """Metadata filters; every non-empty field is combined with AND.

    `polarity` is a tuple of allowed values (OR inside the field); `factors`
    requires ALL listed lexicon-v2 factors to be present."""

    product_id: str | None = None
    brand: str | None = None
    category: str | None = None
    polarity: tuple[str, ...] = ()
    min_rating: int | None = None
    max_rating: int | None = None
    factors: tuple[str, ...] = ()
    year_from: int | None = None
    year_to: int | None = None
    canonical_only: bool = False

    def to_where(self) -> dict | None:
        #Translate into a Chroma `where` clause
        bad = set(self.polarity) - set(POLARITIES)
        if bad:
            raise ValueError(f"unknown polarity {sorted(bad)}; allowed: {POLARITIES}")

        clauses: list[dict] = []
        for key, value in (("product_id", self.product_id), ("brand", self.brand),
                           ("category", self.category)):
            if value:
                clauses.append({key: value})
        if self.polarity:
            clauses.append({"polarity": {"$in": list(self.polarity)}})
        if self.min_rating is not None:
            clauses.append({"rating": {"$gte": int(self.min_rating)}})
        if self.max_rating is not None:
            clauses.append({"rating": {"$lte": int(self.max_rating)}})
        if self.year_from is not None:
            clauses.append({"year": {"$gte": int(self.year_from)}})
        if self.year_to is not None:
            clauses.append({"year": {"$lte": int(self.year_to)}})
        if self.canonical_only:
            clauses.append({"is_canonical": True})
        for name in self.factors:
            clauses.append({f"f_{name}": True})

        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def default_dedup(filters: Filters) -> Filters:
    #Without a product filter, keep canonical copies only (cross-product syndication)
    if filters.product_id or filters.canonical_only:
        return filters
    return replace(filters, canonical_only=True)


@dataclass
class Hit:
    #One retrieved review: id, stored text, cosine distance and metadata
    review_id: str
    text: str
    distance: float
    metadata: dict = field(default_factory=dict)

    @property
    def factors(self) -> list[str]:
        #Lexicon-v2 factors flagged on this review
        return [k[2:] for k, v in self.metadata.items() if k.startswith("f_") and v]


@dataclass
class FactorEvidence:
    """One factor in a complaint profile: frequency, contrast and typical reviews.

    `share` is the share of in-scope negative reviews flagging the factor,
    `share_pos` the same share among in-scope positive reviews (None if none).
    """

    factor: str
    n: int
    share: float
    examples: list[Hit]
    share_pos: float | None = None

    @property
    def excess(self) -> float | None:
        """share - share_pos: how much more often negatives mention the factor."""
        return None if self.share_pos is None else self.share - self.share_pos


@dataclass
class Profile:
    """Factor frequencies within a scope (product / brand / category) + typical reviews.

    Shares do not sum to 1 (a review can carry several factors). For examples,
    `Hit.distance` is the cosine distance to the factor centroid (lower = more
    typical), not to a query. `ranking` is "excess" (contrast with positives)
    or "share" (fallback when fewer than MIN_POS_FOR_CONTRAST positives).
    """

    where: dict | None
    n_docs: int
    n_pos: int
    truncated: bool
    ranking: str
    factors: list[FactorEvidence]
    no_factor: FactorEvidence


def mmr_select(query_vec: np.ndarray, doc_vecs: np.ndarray, k:int,
               lambda_: float = 0.7) -> list[int]:
    """Greedy MMR over L2-normalized vectors, returns indices into `doc_vecs`.
    score = lambda_ * sim(query, doc) - (1 - lambda_) * max sim(doc, selected).
    lambda_ = 1 reduces to plain relevance ranking"""

    if len(doc_vecs) == 0:
        return []
    sim_q = doc_vecs @ query_vec
    selected: list[int] = []
    candidates = list(range(len(doc_vecs)))
    while candidates and len(selected) < k:
        if not selected:
            best = candidates[int(np.argmax(sim_q[candidates]))]
        else:
            redundancy = (doc_vecs[candidates] @ doc_vecs[selected].T).max(axis=1)
            scores = lambda_ * sim_q[candidates] - (1 - lambda_) * redundancy
            best = candidates[int(np.argmax(scores))]
        selected.append(best)
        candidates.remove(best)
    return selected


class Retriever:
    #Query encoder + Chroma collection, loaded once

    def __init__(self, collection: str = COLLECTION, model_name: str = EMBED_MODEL):
        #Open the persistent collection and load the encoder on CPU
        self.col = get_client().get_collection(collection)
        self.model = SentenceTransformer(model_name, device="cpu")
        sample = self.col.get(limit=1, include=["metadatas"])["metadatas"][0]
        self.factor_names = sorted(k[2:] for k in sample if k.startswith("f_"))

    def embed(self, query: str) -> np.ndarray:
        #L2-normalized float32 query embedding, shape (1, dim)
        return self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)

    def search(self, query: str, k: int = 10, filters: Filters | None = None,
               mmr: bool = False, fetch_k: int = 50, lambda_: float = 0.7) -> list[Hit]:
        #Top-k reviews for `query` under `filters`, optionally MMR re-ranked
        filters = default_dedup(filters or Filters())
        unknown = set(filters.factors) - set(self.factor_names)
        if unknown:
            raise ValueError(f"unknown factor(s) {sorted(unknown)}; known: {self.factor_names}")

        q = self.embed(query)
        include = ["documents", "metadatas", "distances"] + (["embeddings"] if mmr else [])
        res = self.col.query(query_embeddings=q, n_results=max(fetch_k, k) if mmr else k,
                             where=filters.to_where(), include=include)
        ids = res["ids"][0]
        if not ids:
            return []
        hits = [Hit(review_id=i, text=d, distance=float(dist), metadata=m)
                for i, d, dist, m in zip(ids, res["documents"][0],
                                         res["distances"][0], res["metadatas"][0])]
        if mmr:
            order = mmr_select(q[0], np.asarray(res["embeddings"][0], dtype=np.float32),
                               k, lambda_)
            hits = [hits[i] for i in order]
        return hits[:k]

    def profile(self, filters: Filters, top_factors: int = 5, per_factor: int = 3,
                exclude: tuple[str, ...] = ("return_intent",),
                max_docs: int = 50_000) -> Profile:
        """Aggregate evidence for 'main complaints' questions within a scope.

        Requires a scope (product_id, brand or category); polarity defaults to
        negative. A factor MENTION is not a complaint (scent is often praised
        even inside negative reviews), so factors are ranked by EXCESS share:
        share among in-scope negatives minus share among in-scope positives.
        Caveats (heuristic, documented): positives are capped at 20/product in
        the index, so at product level share_pos is noisy, and at brand/category
        level it weights products equally. Below MIN_POS_FOR_CONTRAST positives,
        ranking falls back to raw share.

        For each top factor, the `per_factor` reviews closest to the factor's
        centroid are returned; a review (or an identical text posted on another
        product) is never shown twice. Reviews with no ranked factor form the
        `no_factor` group. Outcome factors in `exclude` are not ranked.
        """
        filters = default_dedup(filters or Filters())
        if not (filters.product_id or filters.brand or filters.category):
            raise ValueError("profile() needs a scope: product_id, brand or category")
        neg_filters = replace(filters, polarity=filters.polarity or ("negative",))
        where = neg_filters.to_where()

        res = self.col.get(where=where, include=["documents", "metadatas", "embeddings"],
                           limit=max_docs)
        ids, docs, metas = res["ids"], res["documents"], res["metadatas"]
        n = len(ids)

        pos_metas = self.col.get(where=replace(filters, polarity=("positive",)).to_where(),
                                 include=["metadatas"], limit=max_docs)["metadatas"]
        n_pos = len(pos_metas)
        ranking = "excess" if n_pos >= MIN_POS_FOR_CONTRAST else "share"

        if n == 0:
            return Profile(where, 0, n_pos, False, ranking, [],
                           FactorEvidence("no_factor", 0, 0.0, []))
        emb = np.asarray(res["embeddings"], dtype=np.float32)
        used: set[int] = set()
        seen_texts: set[str] = set()

        def typical(idx: np.ndarray) -> list[Hit]:
            """Reviews of `idx` closest to their normalised centroid, skipping used ones."""
            c = emb[idx].mean(axis=0)
            c /= np.linalg.norm(c) or 1.0
            out: list[Hit] = []
            for j in idx[np.argsort(-(emb[idx] @ c))]:
                j = int(j)
                text_key = " ".join(docs[j].lower().split())
                if j in used or text_key in seen_texts:
                    continue
                used.add(j)
                seen_texts.add(text_key)
                out.append(Hit(ids[j], docs[j], float(1 - emb[j] @ c), metas[j]))
                if len(out) == per_factor:
                    break
            return out

        names = [f for f in self.factor_names if f not in exclude]
        flags = {f: np.fromiter((bool(m.get(f"f_{f}")) for m in metas), dtype=bool, count=n)
                 for f in names}
        share = {f: float(flags[f].sum()) / n for f in names}
        share_pos = {f: (sum(bool(m.get(f"f_{f}")) for m in pos_metas) / n_pos if n_pos else None)
                     for f in names}

        def rank_key(f: str):
            """Sort key: highest excess (or share in fallback) first, then name."""
            score = share[f] - share_pos[f] if ranking == "excess" else share[f]
            return (-score, f)

        ranked = [f for f in sorted(names, key=rank_key) if flags[f].any()][:top_factors]
        factors = [FactorEvidence(f, int(flags[f].sum()), share[f],
                                  typical(np.flatnonzero(flags[f])), share_pos[f])
                   for f in ranked]

        idx = np.flatnonzero(~np.column_stack([flags[f] for f in names]).any(axis=1))
        no_factor = FactorEvidence("no_factor", len(idx), len(idx) / n,
                                   typical(idx) if len(idx) else [])
        return Profile(where, n, n_pos, n == max_docs, ranking, factors, no_factor)


def main() -> None:
    """CLI for manual retrieval checks (semantic search or aggregate profile)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query", nargs="?", default="")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--product-id")
    ap.add_argument("--brand")
    ap.add_argument("--category")
    ap.add_argument("--polarity", nargs="+", default=())
    ap.add_argument("--min-rating", type=int)
    ap.add_argument("--max-rating", type=int)
    ap.add_argument("--factor", nargs="+", default=(), dest="factors")
    ap.add_argument("--year-from", type=int)
    ap.add_argument("--year-to", type=int)
    ap.add_argument("--mmr", action="store_true")
    ap.add_argument("--profile", action="store_true",
                    help="aggregate complaint profile (needs --product-id, --brand or --category)")
    args = ap.parse_args()
    if not args.profile and not args.query:
        ap.error("a query is required unless --profile is used")

    filters = Filters(product_id=args.product_id, brand=args.brand, category=args.category,
                      polarity=tuple(args.polarity), min_rating=args.min_rating,
                      max_rating=args.max_rating, factors=tuple(args.factors),
                      year_from=args.year_from, year_to=args.year_to)

    t0 = time.perf_counter()
    retriever = Retriever()
    t1 = time.perf_counter()

    if args.profile:
        prof = retriever.profile(filters)
        t2 = time.perf_counter()
        print(f"where = {prof.where}")
        print(f"load {t1 - t0:.1f} s | profile {1000 * (t2 - t1):.0f} ms | "
              f"{prof.n_docs:,} in scope, {prof.n_pos:,} positives | ranking: {prof.ranking}"
              f"{' | TRUNCATED' if prof.truncated else ''}\n")
        for fe in [*prof.factors, prof.no_factor]:
            pos = "  n/a " if fe.share_pos is None else f"{fe.share_pos:6.1%}"
            exc = "  n/a " if fe.excess is None else f"{fe.excess:+6.1%}"
            print(f"{fe.factor:<22} neg {fe.share:6.1%} | pos {pos} | excess {exc}  (n={fe.n:,})")
            for h in fe.examples:
                print(f"    d={h.distance:.3f} | {h.metadata['rating']}* | {h.text[:140]!r}")
        return

    hits = retriever.search(args.query, k=args.k, filters=filters, mmr=args.mmr)
    t2 = time.perf_counter()
    print(f"where = {filters.to_where()}")
    print(f"load {t1 - t0:.1f} s | query {1000 * (t2 - t1):.0f} ms | {len(hits)} hits\n")
    for h in hits:
        md = h.metadata
        print(f"d={h.distance:.3f} | {md['rating']}* | {md['brand']} | {md['product_name'][:35]}"
              f" | {','.join(h.factors) or '-'}")
        print(f"    {h.text[:160]!r}")


if __name__ == "__main__":
    main()