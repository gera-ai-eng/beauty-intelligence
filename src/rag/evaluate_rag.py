"""Evaluate the RAG system on the hand-made question set (eval/rag_questions.jsonl).

Part 1 - retrieval (model-independent): for every "specific" question, run the
same search as the generator (k = K) without and with MMR. Relevance = regex
match on the retrieved text (silver labels; limit: the regex also matches
negated mentions). Metrics: hit@k, precision@k, MRR@k, compared with the base
rate (share of matching reviews in the scope, same polarity) -> lift.

Part 2 - answers, per model: every question through RAG.answer(mode="auto").
Answers are appended to eval/runs/answers_<model>.jsonl (resumable). Automatic
metrics: routing accuracy, refusal recall on unanswerable questions (and at
which level), false-refusal rate, invalid citations, citations per bullet,
"dump" bullets (> DUMP_THRESHOLD ids), uncited bullets, silver support of
citations (specific questions: share of cited reviews matching the regex),
percentages quoted in profile answers (should be 0), latency.
Faithfulness is rated by hand afterwards on a sample.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH
from src.rag.generate import (CITE_GROUP_RE, CITE_ID_RE, FAST_MODEL, QUALITY_MODEL, RAG,
                              MAX_DISTANCE, REFUSAL)
from src.rag.retrieve import Retriever
from src.rag.validate_questions import load_questions, scope_frame, to_filters

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "eval" / "runs"
REPORT_PATH = PROJECT_ROOT / "reports" / "rag_eval.json"
K = 8
DUMP_THRESHOLD = 4
BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
PCT_RE = re.compile(r"\d+(?:\.\d+)?\s?%")


def rnd(x, nd: int = 3):
    #Round to a JSON-friendly float (None for missing / NaN)
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else round(x, nd)


def slug(model: str) -> str:
    #File-system friendly model name
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def retrieval_eval(retriever: Retriever, questions: list[dict]) -> tuple[dict, pd.DataFrame]:
    #Silver-label retrieval metrics for specific questions, plain vs MMR
    rows = []
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        for q in questions:
            if q["type"] != "specific" or not q["relevant_regex"]:
                continue
            rx = re.compile(q["relevant_regex"], re.IGNORECASE)
            scope = scope_frame(con, q["filters"])
            negneu = scope[scope["rating"] <= 3]
            base = float(negneu["text"].map(lambda t: bool(rx.search(t))).mean())
            for mmr in (False, True):
                hits = retriever.search(q["question"], k=K, filters=to_filters(q["filters"]),
                                        mmr=mmr)
                rel = [bool(rx.search(h.text)) for h in hits]
                first = next((i for i, r in enumerate(rel, start=1) if r), None)
                rows.append({"id": q["id"], "mmr": mmr, "base_rate": round(base, 3),
                             f"hit@{K}": any(rel), "hit@3": any(rel[:3]),
                             f"precision@{K}": sum(rel) / K, "precision@3": sum(rel[:3]) / 3,
                             "rr": 1 / first if first else 0.0})
    df = pd.DataFrame(rows)
    summary = {}
    for mmr, g in df.groupby("mmr"):
        summary["mmr" if mmr else "plain"] = {
            "n_questions": int(len(g)),
            f"hit@{K}": rnd(g[f"hit@{K}"].mean()), "hit@3": rnd(g["hit@3"].mean()),
            f"precision@{K}": rnd(g[f"precision@{K}"].mean()),
            "precision@3": rnd(g["precision@3"].mean()),
            f"mrr@{K}": rnd(g["rr"].mean()),
            "mean_base_rate": rnd(g["base_rate"].mean()),
            f"lift_precision@{K}": rnd(g[f"precision@{K}"].mean() / g["base_rate"].mean()),
        }
    return summary, df


def bullet_citations(text: str) -> list[int]:
    #Number of distinct cited ids on each bullet line
    counts = []
    for line in text.splitlines():
        if BULLET_RE.match(line):
            ids = {n for g in CITE_GROUP_RE.findall(line) for n in CITE_ID_RE.findall(g)}
            counts.append(len(ids))
    return counts


def refusal_kind(text: str) -> str:
    """'full' (answer starts with the sentinel), 'hedged' (sentinel later), or 'none'.

    Manual rating showed models often abstain at the END of an answer (llama),
    which a starts-with check misses.
    """
    upper = text.upper()
    if upper.lstrip("*#- ").startswith(REFUSAL):
        return "full"
    return "hedged" if REFUSAL in upper else "none"


def quotes_new_pct(text: str, question: str) -> bool:
    #True if the answer quotes a percentage that is not already in the question
    in_question = set(PCT_RE.findall(question))
    return any(p not in in_question for p in PCT_RE.findall(text))


def run_answers(rag: RAG, model: str, questions: list[dict], path: Path) -> None:
    #Answer every question not yet in `path` and append one JSON line per answer
    done = set()
    if path.exists():
        done = {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip()}
    todo = [q for q in questions if q["id"] not in done]
    print(f"\n[{model}] {len(todo)} questions to answer ({len(done)} already in {path.name})")
    with path.open("a", encoding="utf-8") as fh:
        for i, q in enumerate(todo, start=1):
            ans = rag.answer(q["question"], filters=to_filters(q["filters"]), mode="auto",
                             k=K, model=model)
            rec = ans.to_dict()
            rec.pop("prompt", None)
            rec.update(id=q["id"], type=q["type"])
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  {i:>2}/{len(todo)} {q['id']:<4} {ans.mode:<7} refused={ans.refused!s:<5} "
                  f"cited={len(ans.citations):>2} invalid={len(ans.invalid_citations)} "
                  f"{ans.timings['total_s']:>6.1f} s")


def answer_metrics(records: list[dict], questions: list[dict],
                   retriever: Retriever) -> tuple[dict, pd.DataFrame]:
    #Per-question automatic checks and their summary for one model
    qmap = {q["id"]: q for q in questions}
    rows = []
    for r in records:
        q = qmap[r["id"]]
        bullets = [] if r["refused"] else bullet_citations(r["text"])
        cited = [c["review_id"] for c in r["citations"]]
        support = None
        if q["type"] == "specific" and q["relevant_regex"] and cited and not r["refused"]:
            rx = re.compile(q["relevant_regex"], re.IGNORECASE)
            docs = retriever.col.get(ids=cited, include=["documents"])["documents"]
            support = float(np.mean([bool(rx.search(d)) for d in docs]))
        rows.append({
            "id": r["id"], "type": q["type"], "mode": r["mode"],
            "route_ok": r["mode"] == q["expected_mode"],
            "expect_refusal": q["expect_refusal"], "refused": r["refused"],
            "refusal_source": r["refusal_source"],
            "refusal_kind": refusal_kind(r["text"]),
            "n_cited": len(cited), "n_invalid": len(r["invalid_citations"]),
            "n_bullets": len(bullets),
            "cites_per_bullet": float(np.mean(bullets)) if bullets else None,
            "uncited_bullets": sum(b == 0 for b in bullets),
            "dump": any(b > DUMP_THRESHOLD for b in bullets),
            "support": support,
            "pct_quoted": quotes_new_pct(r["text"], q["question"]) if r["mode"] == "profile" else None,
            "total_s": r["timings"]["total_s"], "llm_s": r["timings"].get("llm_s", 0.0),
        })
    df = pd.DataFrame(rows)
    ans = df[~df["expect_refusal"]]
    answered = ans[~ans["refused"]]
    una = df[df["expect_refusal"]]
    summary = {
        "n_questions": int(len(df)),
        "routing_accuracy": rnd(df["route_ok"].mean()),
        "refusal_recall_unanswerable": rnd(una["refused"].mean()),
        "refusal_source_unanswerable": una["refusal_source"].fillna("none").value_counts().to_dict(),
        "false_refusal_rate": rnd(ans["refused"].mean()),
        "refusal_rate_by_type": {t: rnd(g["refused"].mean()) for t, g in df.groupby("type")},
        "refusal_kind_unanswerable": una["refusal_kind"].value_counts().to_dict(),
        "abstention_unanswerable": rnd(una["refusal_kind"].isin(["full", "hedged"]).mean()),
        "refusal_kind_answerable": ans["refusal_kind"].value_counts().to_dict(),
        "answers_with_invalid_citation": rnd((answered["n_invalid"] > 0).mean()),
        "mean_citations_per_answer": rnd(answered["n_cited"].mean(), 2),
        "mean_cites_per_bullet": rnd(answered["cites_per_bullet"].mean(), 2),
        "share_uncited_bullets": rnd(answered["uncited_bullets"].sum()
                                     / max(int(answered["n_bullets"].sum()), 1)),
        "regex_citation_support_specific": rnd(df["support"].dropna().mean()),
        "profile_answers_quoting_pct": rnd(df["pct_quoted"].dropna().astype(float).mean()),
        "median_total_s_by_mode": {m: rnd(g["total_s"].median(), 1)
                                   for m, g in df[df["llm_s"] > 0].groupby("mode")},
        "total_minutes": rnd(df["total_s"].sum() / 60, 1),
    }
    return summary, df


def main() -> None:
    #Run retrieval and/or answer evaluation and write reports/rag_eval.json
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=[QUALITY_MODEL, FAST_MODEL])
    ap.add_argument("--ids", nargs="+", help="evaluate only these question ids")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--skip-retrieval", action="store_true")
    args = ap.parse_args()
    pd.set_option("display.width", 200)

    questions = load_questions()
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    retriever = Retriever()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    report["settings"] = {"k": K, "max_distance": MAX_DISTANCE, "dump_threshold": DUMP_THRESHOLD,
                          "n_questions": len(questions)}

    if not args.skip_retrieval:
        summary, df = retrieval_eval(retriever, questions)
        if len(df):
            print(df.to_string(index=False))
            print(json.dumps(summary, indent=2))
            report["retrieval"] = summary

    if not args.retrieval_only:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        rag = RAG(retriever=retriever)
        ids = {q["id"] for q in questions}
        for model in args.models:
            path = RUNS_DIR / f"answers_{slug(model)}.jsonl"
            run_answers(rag, model, questions, path)
            records = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                       if l.strip() and json.loads(l)["id"] in ids]
            summary, df = answer_metrics(records, questions, retriever)
            print(df.drop(columns=["llm_s"]).to_string(index=False))
            print(json.dumps(summary, indent=2))
            report.setdefault("models", {})[model] = summary

    if not args.ids:
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report -> {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    else:
        print("(subset run: report not written)")


if __name__ == "__main__":
    main()