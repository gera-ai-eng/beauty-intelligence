"""Unit tests for the RAG step (pure functions only: no Chroma, Ollama or DuckDB calls).

Regression cases locked from the step-4 evaluation: citation instruction in the
profile prompt (A01 bug), no-percentage instruction, refusal detection at the
end of an answer, percentages already present in the question (A02 '10%'),
rater context truncated exactly like the prompt.
"""
import re

import numpy as np
import pytest

from src.rag.evaluate_rag import bullet_citations, quotes_new_pct, refusal_kind
from src.rag.generate import (MAX_WORDS, REFUSAL, build_profile_context, build_search_context,
                              choose_mode, format_review, parse_citations)
from src.rag.rating_sheet import clip
from src.rag.retrieve import FactorEvidence, Filters, Hit, Profile, default_dedup, mmr_select
from src.rag.validate_questions import load_questions


def make_hit(i: int, text: str = "some review text", rating: int = 2) -> Hit:
    #Minimal Hit with the metadata keys used by the prompt builders
    return Hit(review_id=f"id{i}", text=text, distance=0.2,
               metadata={"rating": rating, "brand": "Brand", "product_name": "Prod",
                         "year": 2021, "f_scent": True, "f_value": False})


def unit(v) -> np.ndarray:
    #L2-normalised float32 vector
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- Filters
def test_filters_empty_is_none():
    #No filter -> no where clause
    assert Filters().to_where() is None


def test_filters_single_clause_not_wrapped():
    #One filter -> plain dict, no $and
    assert Filters(brand="Tatcha").to_where() == {"brand": "Tatcha"}


def test_filters_combined_with_and():
    #Several filters -> $and with every clause
    where = Filters(product_id="P1", polarity=("negative", "neutral"), min_rating=1,
                    factors=("scent",), canonical_only=True).to_where()
    clauses = where["$and"]
    assert {"product_id": "P1"} in clauses
    assert {"polarity": {"$in": ["negative", "neutral"]}} in clauses
    assert {"rating": {"$gte": 1}} in clauses
    assert {"f_scent": True} in clauses
    assert {"is_canonical": True} in clauses


def test_filters_unknown_polarity_raises():
    #Typos in polarity are rejected instead of silently returning nothing
    with pytest.raises(ValueError):
        Filters(polarity=("negativ",)).to_where()


def test_default_dedup_rules():
    #Canonical only without a product filter; product scope keeps all copies
    assert default_dedup(Filters(product_id="P1")).canonical_only is False
    assert default_dedup(Filters(brand="X")).canonical_only is True
    assert default_dedup(Filters()).canonical_only is True


# ---------------------------------------------------------------- MMR
def test_mmr_lambda_one_is_relevance_order():
    #lambda = 1 reduces to plain similarity ranking
    q = unit([1, 0])
    docs = np.stack([unit([0.5, 0.5]), unit([1, 0.1]), unit([0, 1])])
    assert mmr_select(q, docs, k=3, lambda_=1.0) == [1, 0, 2]


def test_mmr_skips_duplicate():
    #With diversity weight, an exact duplicate of the first pick is not second
    q = unit([1, 0])
    d0 = unit([0.98, 0.199])
    docs = np.stack([d0, d0, unit([0.9, -0.436])])
    assert mmr_select(q, docs, k=2, lambda_=0.5) == [0, 2]


def test_mmr_edge_cases():
    #k larger than candidates and empty input
    q = unit([1, 0])
    assert len(mmr_select(q, np.stack([unit([1, 0])]), k=5)) == 1
    assert mmr_select(q, np.empty((0, 2), dtype=np.float32), k=3) == []


# ---------------------------------------------------------------- routing
@pytest.mark.parametrize("question, filters, expected", [
    ("What are the main complaints?", Filters(product_id="P1"), "profile"),
    ("Summarize the complaints about Tatcha.", Filters(brand="Tatcha"), "profile"),
    ("What are the main complaints?", Filters(), "search"),
    ("Does it pill under makeup?", Filters(product_id="P1"), "search"),
    ("Why do people give low ratings?", Filters(product_id="P1"), "search"),
])
def test_choose_mode_auto(question, filters, expected):
    #Profile needs a scope AND an overview keyword (A13-type miss is expected)
    assert choose_mode(question, filters) == expected


def test_choose_mode_explicit_and_invalid():
    #Explicit mode wins; unknown mode raises
    assert choose_mode("anything", Filters(), "profile") == "profile"
    with pytest.raises(ValueError):
        choose_mode("anything", Filters(), "magic")


# ---------------------------------------------------------------- citations
def test_parse_citations_valid_invalid_order():
    #Order of first appearance, de-duplicated, comma groups, out-of-context ids invalid
    labels = {f"R{i}": make_hit(i) for i in (1, 2, 3)}
    valid, invalid = parse_citations("a [R1][R3] b [R2, R5] c [R1]", labels)
    assert valid == ["R1", "R3", "R2"]
    assert invalid == ["R5"]


def test_parse_citations_requires_brackets():
    #'(R4)' is not a citation: format compliance is measured, not repaired
    labels = {"R4": make_hit(4)}
    assert parse_citations("reviewers (R4) said", labels) == ([], [])


# ---------------------------------------------------------------- prompts
def test_format_review_truncates_and_labels():
    #Header with rating / brand / product / year, text cut at MAX_WORDS
    line = format_review("R1", make_hit(1, text=" ".join(["w"] * (MAX_WORDS + 30))))
    assert line.startswith("[R1] (2 stars, Brand - Prod, 2021) ")
    assert line.endswith(" ...")
    assert len(line.split()) < MAX_WORDS + 15


def test_build_search_context_labels():
    #Labels R1..Rn map to the hits in rank order
    hits = [make_hit(i) for i in range(3)]
    msg, labels = build_search_context("Does it sting?", hits)
    assert list(labels) == ["R1", "R2", "R3"]
    assert labels["R2"].review_id == "id1"
    assert msg.rstrip().endswith("Question: Does it sting?")


def test_build_profile_context_instructions_and_labels():
    #Sequential labels across factors; citation and no-percentage instructions present
    prof = Profile(where=None, n_docs=100, n_pos=20, truncated=False, ranking="excess",
                   factors=[FactorEvidence("no_effect", 30, 0.3, [make_hit(1), make_hit(2)], 0.0)],
                   no_factor=FactorEvidence("no_factor", 15, 0.15, [make_hit(3)]))
    msg, labels = build_profile_context("Main complaints?", prof, Filters(product_id="P1"))
    assert list(labels) == ["R1", "R2", "R3"]
    assert "no identified factor" in msg
    assert "square brackets" in msg
    assert "Do not quote percentages" in msg


# ---------------------------------------------------------------- evaluation helpers
@pytest.mark.parametrize("text, kind", [
    (f"{REFUSAL}: nothing relevant", "full"),
    (f"**{REFUSAL}** nothing relevant", "full"),
    (f"- point [R1]\n{REFUSAL}: hedge", "hedged"),
    ("- a normal answer [R1]", "none"),
])
def test_refusal_kind(text, kind):
    #Refusal at the start vs at the end (llama habit) vs none
    assert refusal_kind(text) == kind


def test_quotes_new_pct_ignores_question_figures():
    #'10%' from the product name is not a quoted statistic (A02 false positive)
    q = "What are the biggest issues with the Niacinamide 10% + Zinc serum?"
    assert quotes_new_pct("Users of the 10% serum complain [R1]", q) is False
    assert quotes_new_pct("31.3% of reviews mention it [R1]", q) is True


def test_bullet_citations_counts_per_bullet():
    #Distinct ids per bullet line; non-bullet lines ignored
    text = "intro [R9]\n- a [R1][R2]\n* b\n1. c [R3, R4]"
    assert bullet_citations(text) == [2, 0, 2]


def test_clip_matches_prompt_truncation():
    #Rater view is cut like the prompt
    assert clip("a b c d", 2) == "a b ..."
    assert clip("a b", 5) == "a b"


# ---------------------------------------------------------------- evaluation set
def test_question_set_is_consistent():
    #42 questions, expected type counts, regexes compile, refusal flags coherent
    qs = load_questions()
    counts = {t: sum(q["type"] == t for q in qs) for t in
              ("specific", "aggregate", "unanswerable", "trap")}
    assert counts == {"specific": 17, "aggregate": 14, "unanswerable": 8, "trap": 3}
    for q in qs:
        if q["relevant_regex"]:
            re.compile(q["relevant_regex"])
        if q["type"] == "specific":
            assert q["relevant_regex"]
        assert q["expect_refusal"] == (q["type"] == "unanswerable")


def test_ollama_host_env_override(monkeypatch):
    #BI_OLLAMA_HOST overrides the default Ollama URL (trailing slash stripped)
    import importlib
    import src.rag.generate as gen

    monkeypatch.setenv("BI_OLLAMA_HOST", "http://host.docker.internal:11434/")
    try:
        assert importlib.reload(gen).HOST == "http://host.docker.internal:11434"
    finally:
        monkeypatch.delenv("BI_OLLAMA_HOST")
        importlib.reload(gen)
    assert gen.HOST == "http://127.0.0.1:11434"