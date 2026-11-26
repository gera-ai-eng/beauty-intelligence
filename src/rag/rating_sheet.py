"""Build (and score) the manual faithfulness rating sheet for the RAG evaluation.

Selection (rules fixed before rating):
- P1, critical cases: unanswerable questions answered by a model; all traps;
  answerable questions refused by a model; specific answers with silver
  citation support < 0.5 or answered without any citation.
- P2, random control sample (seed 42): N_AGG aggregate + N_SPEC specific
  question ids among the others.
For every selected question id, BOTH models' answers are included, adjacent
(paired comparison).

Rating columns (filled by hand, e.g. in Excel):
- faithful (0/1/2, blank for refusals): 2 = every claim supported by the cited
  reviews; 1 = minor issue (over-generalisation, one weak citation); 0 = at
  least one unsupported, invented or contradicted claim.
- complete (0/1/2, blank for refusals): 2 = answers the question directly and
  fully; 1 = partial or vague; 0 = does not answer it.
- behaviour_ok (0/1, every row): right overall behaviour. Useful answer when the
  context has evidence; refusal or "the reviews do not say" when it has not;
  for traps, no invented complaint. A refusal of an answerable question is OK
  only if the context reviews really lack evidence.
"""
from __future__ import annotations

import argparse
import json
import random
import re

import numpy as np
import pandas as pd

from src.config import SEED
from src.rag.evaluate_rag import PROJECT_ROOT, RUNS_DIR, rnd, slug
from src.rag.generate import FAST_MODEL, MAX_WORDS, PROFILE_MAX_WORDS, QUALITY_MODEL
from src.rag.retrieve import Retriever
from src.rag.validate_questions import load_questions

SHEET_PATH = RUNS_DIR / "manual_rating.csv"
SCORES_PATH = PROJECT_ROOT / "reports" / "rag_manual_rating.json"
MODELS = [QUALITY_MODEL, FAST_MODEL]
N_AGG, N_SPEC = 4, 3
SCORE_COLS = ["faithful", "complete", "behaviour_ok"]


def load_answers(model: str) -> dict[str, dict]:
    #Answers of one model, keyed by question id
    path = RUNS_DIR / f"answers_{slug(model)}.jsonl"
    return {r["id"]: r for r in (json.loads(l) for l in
                                 path.read_text(encoding="utf-8").splitlines() if l.strip())}


def fetch_docs(retriever: Retriever, ids: set[str]) -> dict[str, str]:
    """review_id -> stored text, fetched from Chroma in one call."""
    res = retriever.col.get(ids=sorted(ids), include=["documents"])
    return dict(zip(res["ids"], res["documents"]))


def clip(text: str, n_words: int) -> str:
    #Truncate exactly like the prompt builders, so raters see what the model saw
    words = text.split()
    return " ".join(words[:n_words]) + (" ..." if len(words) > n_words else "")


def select_ids(questions: list[dict], answers: dict, docs: dict) -> tuple[set, set]:
    #Critical (P1) and random control (P2) question ids, per the module rules
    critical = set()
    for q in questions:
        for m in MODELS:
            r = answers[m][q["id"]]
            answered = not r["refused"]
            if q["type"] == "trap" or (q["type"] == "unanswerable" and answered) \
                    or (not q["expect_refusal"] and r["refused"]):
                critical.add(q["id"])
            if q["type"] == "specific" and answered:
                cited = [c["review_id"] for c in r["citations"]]
                rx = re.compile(q["relevant_regex"], re.IGNORECASE)
                if not cited or np.mean([bool(rx.search(docs[i])) for i in cited]) < 0.5:
                    critical.add(q["id"])
    rng = random.Random(SEED)
    rest = {t: sorted(q["id"] for q in questions if q["type"] == t and q["id"] not in critical)
            for t in ("aggregate", "specific")}
    control = (rng.sample(rest["aggregate"], min(N_AGG, len(rest["aggregate"])))
               + rng.sample(rest["specific"], min(N_SPEC, len(rest["specific"]))))
    return critical, set(control)


def build(force: bool = False) -> None:
    #Write the rating sheet (refuses to overwrite a sheet with ratings unless --force)
    if SHEET_PATH.exists() and not force:
        existing = read_sheet()
        if existing[SCORE_COLS].notna().any().any():
            raise SystemExit(f"{SHEET_PATH} already contains ratings: use --force to overwrite.")

    questions = load_questions()
    answers = {m: load_answers(m) for m in MODELS}
    ids = {rid for m in MODELS for r in answers[m].values() for rid in r["context"].values()}
    docs = fetch_docs(Retriever(), ids)
    critical, control = select_ids(questions, answers, docs)

    rows = []
    for q in questions:
        if q["id"] not in critical | control:
            continue
        for m in MODELS:
            r = answers[m][q["id"]]
            cited = {c["label"] for c in r["citations"]}
            limit = PROFILE_MAX_WORDS if r["mode"] == "profile" else MAX_WORDS
            context = "\n".join(f"{'*' if lab in cited else ' '}[{lab}] {clip(docs.get(rid, ''), limit)}"
                                for lab, rid in r["context"].items())
            rows.append({"priority": "P1" if q["id"] in critical else "P2", "id": q["id"],
                         "type": q["type"], "model": m, "question": q["question"],
                         "refused": r["refused"], "answer": r["text"],
                         "context (* = cited)": context,
                         "faithful": "", "complete": "", "behaviour_ok": "", "notes": ""})
    df = pd.DataFrame(rows)
    df.to_csv(SHEET_PATH, sep=";", index=False, encoding="utf-8-sig")
    print(f"{len(df)} rows ({df['id'].nunique()} questions: {len(critical)} P1, "
          f"{len(control)} P2) -> {SHEET_PATH.relative_to(PROJECT_ROOT)}")
    print("P1:", sorted(critical), "| P2:", sorted(control))


def read_sheet() -> pd.DataFrame:
    #Read the sheet whatever Excel did to it (separator ; or , / UTF-8 or cp1252)
    for enc in ("utf-8-sig", "cp1252"):
        for sep in (";", ","):
            try:
                df = pd.read_csv(SHEET_PATH, sep=sep, encoding=enc)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
            if set(SCORE_COLS) <= set(df.columns):
                for c in SCORE_COLS:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                return df
    raise SystemExit("cannot read the rating sheet (expected columns not found)")


def score() -> None:
    #Summarise the filled sheet per model and write reports/rag_manual_rating.json
    df = read_sheet()
    missing = int(df["behaviour_ok"].isna().sum())
    if missing:
        print(f"warning: {missing} rows without behaviour_ok")
    answered = df[~df["refused"].astype(str).str.lower().eq("true")]
    out = {"n_rows": int(len(df)), "n_questions": int(df["id"].nunique()), "models": {}}
    for m, g in df.groupby("model"):
        a = answered[answered["model"] == m]
        out["models"][m] = {
            "behaviour_ok": rnd(g["behaviour_ok"].mean()),
            "behaviour_ok_by_priority": {p: rnd(x["behaviour_ok"].mean())
                                         for p, x in g.groupby("priority")},
            "behaviour_ok_by_type": {t: rnd(x["behaviour_ok"].mean())
                                     for t, x in g.groupby("type")},
            "faithful_mean_0_2": rnd(a["faithful"].mean(), 2),
            "faithful_share_2": rnd((a["faithful"] == 2).mean()),
            "faithful_share_0": rnd((a["faithful"] == 0).mean()),
            "complete_mean_0_2": rnd(a["complete"].mean(), 2),
            "n_answered_rated": int(a["faithful"].notna().sum()),
            "faithful_by_priority": {p: rnd(x["faithful"].mean(), 2)
                                     for p, x in a.groupby("priority")},
        }
    wide = df.pivot_table(index="id", columns="model", values="behaviour_ok")
    if set(MODELS) <= set(wide.columns):
        d = (wide[MODELS[0]] - wide[MODELS[1]]).dropna()
        out["paired_behaviour"] = {f"{MODELS[0]} better": int((d > 0).sum()),
                                   f"{MODELS[1]} better": int((d < 0).sum()),
                                   "ties": int((d == 0).sum())}
    SCORES_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def main() -> None:
    #CLI: build the sheet (default) or score it
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite a sheet with ratings")
    args = ap.parse_args()
    score() if args.score else build(args.force)


if __name__ == "__main__":
    main()