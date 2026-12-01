"""Tests for the priority score (src/priority/score.py) on a tiny in-memory DuckDB."""
from __future__ import annotations

import json
import math

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.priority.score import (
    OUT_COLS, PRODUCTS_SQL, add_names, add_parent, aggregate, build_report,
    compute_scores, safe_div, wilson_lower,
)


def make_rows() -> pd.DataFrame:
    #Hand-built reviews: 2 products, 2 brands, 1 category, 10 non-canonical copies on P2
    rows: list[dict] = []

    def add(n, product, brand, rating, canonical=True, **flags):
        #Append n identical reviews with the given factor flags
        for _ in range(n):
            rows.append(dict(
                review_id=f"r{len(rows):04d}", product_id=product, product_name=f"Name {product}",
                brand_name=brand, secondary_category="Cat", rating=rating, is_canonical=canonical,
                f_no_effect=flags.get("no_effect", False), f_scent=flags.get("scent", False),
                f_return_intent=flags.get("return_intent", False),
            ))

    add(15, "P1", "A", 1, no_effect=True, return_intent=True)
    add(15, "P1", "A", 2, no_effect=True, scent=True)
    add(5, "P1", "A", 1, scent=True)
    add(5, "P1", "A", 2)
    add(24, "P1", "A", 5, scent=True)
    add(36, "P1", "A", 4)
    add(5, "P2", "B", 1, no_effect=True)
    add(15, "P2", "B", 2)
    add(30, "P2", "B", 5)
    add(10, "P2", "B", 1, canonical=False, no_effect=True)
    return pd.DataFrame(rows)


@pytest.fixture
def con():
    #In-memory DuckDB with reviews_clean, review_canonical and review_factors
    df = make_rows()
    c = duckdb.connect()
    c.register("df", df)
    c.execute("CREATE TABLE reviews_clean AS SELECT review_id, product_id, product_name, "
              "brand_name, secondary_category, rating FROM df")
    c.execute("CREATE TABLE review_canonical AS SELECT review_id, is_canonical FROM df")
    c.execute("CREATE TABLE review_factors AS SELECT review_id, f_no_effect, f_scent, "
              "f_return_intent, CAST(f_no_effect AS INT) + CAST(f_scent AS INT) AS n_cause_factors "
              "FROM df")
    c.unregister("df")
    yield c
    c.close()


@pytest.fixture
def scores(con):
    #Full scoring pipeline on the tiny database
    s = add_names(compute_scores(aggregate(con)), con.execute(PRODUCTS_SQL).df())
    return add_parent(s)[OUT_COLS]


def row(s: pd.DataFrame, level: str, scope: str, factor: str) -> pd.Series:
    #The single row of a (level, scope_id, factor) triple
    sel = s[(s["level"] == level) & (s["scope_id"] == scope) & (s["factor"] == factor)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_wilson_known_values():
    #Wilson lower bound matches the textbook value, is 0 for k = 0 and NaN for n = 0
    assert float(wilson_lower(50, 100)) == pytest.approx(0.4038, abs=1e-3)
    assert float(wilson_lower(0, 40)) == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(float(wilson_lower(0, 0)))


def test_wilson_tightens_with_sample_size():
    #Same proportion, larger n -> higher lower bound, always below the proportion
    assert float(wilson_lower(5, 10)) < float(wilson_lower(50, 100)) < 0.5


def test_safe_div_zero_denominator():
    #Division by zero gives NaN, not inf or a warning
    out = safe_div([1.0, 2.0], [0.0, 4.0])
    assert math.isnan(out[0]) and out[1] == pytest.approx(0.5)


def test_aggregate_canonical_only_above_product(scores):
    #Product level counts all displayed rows; brand / global count canonical rows only
    p2 = row(scores, "product", "P2", "no_effect")
    assert (p2["n_neg"], p2["k_neg"]) == (30, 15)
    b = row(scores, "brand", "B", "no_effect")
    assert (b["n_neg"], b["k_neg"]) == (20, 5)
    g = row(scores, "global", "all", "no_effect")
    assert (g["n_all"], g["n_neg"], g["k_neg"]) == (150, 60, 35)


def test_eligibility_rules(scores):
    #k_neg < MIN_K and outcome factors get no score; top factor of P1 ranks first
    assert math.isnan(row(scores, "brand", "B", "no_effect")["score"])
    outcome = scores[scores["factor"] == "return_intent"]
    assert outcome["is_outcome"].all() and outcome["score"].isna().all()
    p1 = row(scores, "product", "P1", "no_effect")
    assert p1["score"] > 0 and p1["rank"] == 1


def test_excess_zero_when_positives_mention_as_much(scores):
    #Scent: 50% of negatives but 40% of positives -> Wilson lb below 0.4 -> excess and score 0
    r = row(scores, "product", "P1", "scent")
    assert r["rate"] == pytest.approx(0.5)
    assert r["share_pos"] == pytest.approx(0.4)
    assert r["excess_lb"] == 0.0 and r["score"] == 0.0


def test_score_formula(scores):
    #Score is the product of its four documented components
    r = row(scores, "product", "P1", "no_effect")
    expected = r["excess_lb"] * np.log1p(r["k_neg"]) * r["severity"] * max(r["impact"], 0.0)
    assert r["score"] == pytest.approx(expected)


def test_severity_is_global(scores):
    #Severity = P(1 star | neg, factor) / P(1 star | neg) on canonical reviews, same at every level
    expected = (20 / 35) / (25 / 60)
    sev = scores.loc[scores["factor"] == "no_effect", "severity"]
    assert sev.to_numpy() == pytest.approx(np.full(len(sev), expected))


def test_impact_shrunk_between_local_and_global(scores):
    #Shrunk impact lies between the raw scope delta and the global delta
    r = row(scores, "product", "P1", "no_effect")
    assert r["delta"] == pytest.approx(279 / 70 - 45 / 30)
    lo, hi = sorted([r["delta"], r["delta_global"]])
    assert lo <= r["impact"] <= hi


def test_parent_rates(scores):
    #Product parent = its category, brand parent = global, global has no parent
    p1 = row(scores, "product", "P1", "no_effect")
    cat = row(scores, "category", "Cat", "no_effect")
    assert p1["rate_parent"] == pytest.approx(cat["rate"])
    assert p1["over_index"] == pytest.approx(p1["rate_lb"] / cat["rate"])
    a = row(scores, "brand", "A", "no_effect")
    g = row(scores, "global", "all", "no_effect")
    assert a["rate_parent"] == pytest.approx(g["rate"])
    assert math.isnan(g["rate_parent"])


def test_display_names(scores):
    #Product rows get catalog names; brand rows have no category
    p1 = row(scores, "product", "P1", "no_effect")
    assert (p1["scope_name"], p1["brand"], p1["category"]) == ("Name P1", "A", "Cat")
    a = row(scores, "brand", "A", "no_effect")
    assert a["brand"] == "A" and pd.isna(a["category"])


def test_report_is_json_safe(scores):
    #The report serialises without NaN tokens and contains no path
    text = json.dumps(build_report(scores, 1.0), allow_nan=False)
    assert "NaN" not in text and ":\\" not in text and "/home" not in text