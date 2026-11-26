"""Validate the hand-written RAG evaluation set (eval/rag_questions.jsonl).

Checks the schema, compiles each relevance regex (Python `re`, case-insensitive:
the same engine the evaluation will use) and measures how often it matches in
the question's scope, so that a "specific" question really has evidence and an
"unanswerable" one really has none. Rules are fixed before looking at results:
specific needs >= MIN_SPECIFIC_MATCHES negative/neutral matches, unanswerable
allows <= MAX_UNANSWERABLE_MATCHES matches; traps are reviewed by hand.

Also prints the router's mode per question. Routing accuracy is a reported
metric, not something to tune on this set.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH
from src.ml.data import build_text
from src.rag.generate import choose_mode
from src.rag.retrieve import Filters

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = PROJECT_ROOT / "eval" / "rag_questions.jsonl"
TYPES = {"specific", "aggregate", "unanswerable", "trap"}
REQUIRED = {"id", "type", "question", "filters", "expected_mode", "expect_refusal",
            "relevant_regex", "notes"}
SCOPE_COLUMNS = {"product_id": "product_id", "brand": "brand_name",
                 "category": "secondary_category"}
MIN_SPECIFIC_MATCHES = 20
MAX_UNANSWERABLE_MATCHES = 2


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    #Read the JSONL file; check required keys, types and id uniqueness
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        q = json.loads(line)
        missing = REQUIRED - q.keys()
        if missing:
            raise ValueError(f"line {n}: missing keys {sorted(missing)}")
        if q["type"] not in TYPES:
            raise ValueError(f"line {n}: unknown type {q['type']!r}")
        rows.append(q)
    dup = [i for i, c in Counter(q["id"] for q in rows).items() if c > 1]
    if dup:
        raise ValueError(f"duplicate ids: {dup}")
    return rows


def to_filters(d: dict) -> Filters:
    #Build retrieval Filters from a question's `filters` dict
    return Filters(product_id=d.get("product_id"), brand=d.get("brand"),
                   category=d.get("category"), polarity=tuple(d.get("polarity", ())))


def scope_frame(con, filters: dict) -> pd.DataFrame | None:
    #All reviews (>= 5 words) in the question's scope with model text; None if unscoped
    clauses, params = [], []
    for key, col in SCOPE_COLUMNS.items():
        if filters.get(key):
            clauses.append(f"{col} = ?")
            params.append(filters[key])
    if not clauses:
        return None
    df = con.execute(
        "SELECT rating, review_title, review_text FROM reviews_clean "
        f"WHERE text_len_words >= 5 AND {' AND '.join(clauses)}", params).fetchdf()
    df["text"] = np.asarray(build_text(df, use_title=True))
    return df


def main() -> None:
    #Validate every question and print one summary row per question
    questions = load_questions()
    print(f"{len(questions)} questions | "
          + ", ".join(f"{t} {c}" for t, c in Counter(q["type"] for q in questions).items()))

    rows, cache = [], {}
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        for q in questions:
            f = q["filters"]
            routed = choose_mode(q["question"], to_filters(f))
            row = {"id": q["id"], "type": q["type"], "expected": q["expected_mode"],
                   "routed": routed, "route_ok": routed == q["expected_mode"]}

            pattern = q["relevant_regex"]
            if not pattern:
                row["check"] = "NO REGEX" if q["type"] == "specific" else "-"
                rows.append(row)
                continue

            rx = re.compile(pattern, re.IGNORECASE)
            key = json.dumps({k: f.get(k) for k in SCOPE_COLUMNS}, sort_keys=True)
            if key not in cache:
                cache[key] = scope_frame(con, f)
            df = cache[key]
            if df is None:
                row["check"] = "NO SCOPE"
                rows.append(row)
                continue

            hit = df["text"].map(lambda t: bool(rx.search(t)))
            negneu = df["rating"] <= 3
            m_neg, m_pos = int((hit & negneu).sum()), int((hit & ~negneu).sum())
            n_neg, n_pos = int(negneu.sum()), int((~negneu).sum())
            row.update(n_negneu=n_neg, m_negneu=m_neg,
                       share_negneu=round(m_neg / max(n_neg, 1), 3),
                       n_pos=n_pos, m_pos=m_pos, share_pos=round(m_pos / max(n_pos, 1), 3))
            if q["type"] == "specific":
                row["check"] = "OK" if m_neg >= MIN_SPECIFIC_MATCHES else "WEAK"
            elif q["type"] == "unanswerable":
                row["check"] = "OK" if m_neg + m_pos <= MAX_UNANSWERABLE_MATCHES else "CHECK"
            else:
                row["check"] = "REVIEW"
            rows.append(row)

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print(f"\nrouting accuracy: {out['route_ok'].mean():.1%} "
          f"({int(out['route_ok'].sum())}/{len(out)}); misrouted: "
          f"{out.loc[~out['route_ok'], 'id'].tolist()}")
    print("checks:", out["check"].value_counts().to_dict())


if __name__ == "__main__":
    main()