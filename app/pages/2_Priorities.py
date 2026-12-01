"""Priorities: which product issues to fix first (GET /priority and GET /priority/top).

Two tabs:
- By scope: factor ranking of one scope (global, category, brand or product),
  absolute view (score) or specific view (over-index >= 2 versus the parent
  scope), with every score component so the rank can be explained.
- Rankings: (scope, factor) issues ranked across scopes, e.g. the products with
  the most specific reformulation complaints.

The score is heuristic and precomputed (src/priority/score.py); global /
category / brand figures use canonical reviews, product figures all displayed
reviews. No st.stop() inside a tab (it would also stop the other tab).
"""
import altair as alt
import pandas as pd
import streamlit as st

from ui import (brands, call, categories, factor_label, factors, get_client, hbar, page_setup,
                pct, scope_picker)

VIEWS = {"score": "Absolute priority (score)",
         "specific": "Specific to the scope (over-index ≥ 2)"}
LEVELS = {"product": "Products", "brand": "Brands", "category": "Categories"}
COLUMNS = {
    "factor_label": "Factor", "scope_name": "Scope", "brand": "Brand", "category": "Category",
    "k_neg": st.column_config.NumberColumn("Complaints", format="%d"),
    "n_neg": st.column_config.NumberColumn("Negatives in scope", format="%d"),
    "rate": st.column_config.NumberColumn("Share of negatives", format="percent"),
    "share_pos": st.column_config.NumberColumn("Share of positives", format="percent"),
    "excess_lb": st.column_config.NumberColumn("Excess (lower bound)", format="percent"),
    "severity": st.column_config.NumberColumn("Severity", format="%.2f"),
    "impact": st.column_config.NumberColumn("Rating impact", format="%.2f"),
    "over_index": st.column_config.NumberColumn("Over-index vs parent", format="%.1f"),
    "score": st.column_config.NumberColumn("Score", format="%.2f"),
}
EXPLAIN = """
**Score** = specific complaint rate × volume × severity × rating impact:

- *specific rate*: Wilson 95% lower bound of the share of negative reviews (1-2★) mentioning
  the factor, minus its share among positive reviews (4-5★). A factor mentioned as often in
  positive reviews (e.g. scent) is a topic, not a complaint: it scores 0.
- *volume*: ln(1 + number of complaints), so big scopes rank higher without crushing the rest.
- *severity*: how much more often the factor comes with 1★ than 2★ (global, per factor).
- *rating impact*: mean rating without the factor minus with it, shrunk toward the global
  impact for small scopes.

Scored only with at least 10 complaints. **Specific view**: factors whose rate (lower bound)
is at least twice the parent's (global for categories and brands, the product's category for
products), still sorted by score. Return intent is an outcome, shown but not scored.
The score is a heuristic for ranking, not a measured quantity.
"""


def frame(rows: list[dict]) -> pd.DataFrame:
    #API rows as a DataFrame with readable factor names
    df = pd.DataFrame(rows)
    df["factor_label"] = df["factor"].map(factor_label)
    return df


def tooltip(label_col: str, title: str) -> list:
    #Tooltip fields shared by both charts
    return [alt.Tooltip(f"{label_col}:N", title=title),
            alt.Tooltip("score:Q", title="Score", format=".2f"),
            alt.Tooltip("k_neg:Q", title="Complaints", format=","),
            alt.Tooltip("rate:Q", title="Share of negatives", format=".1%"),
            alt.Tooltip("share_pos:Q", title="Share of positives", format=".1%"),
            alt.Tooltip("impact:Q", title="Rating impact", format=".2f"),
            alt.Tooltip("over_index:Q", title="Over-index vs parent", format=".1f")]


def show_scope(res: dict, view: str) -> None:
    #Key figures, score chart and component table of one scope
    c1, c2, c3 = st.columns(3)
    c1.metric("Negative reviews (1-2★)", f"{res['n_neg']:,}")
    c2.metric("Positive reviews (4-5★)", f"{res['n_pos']:,}")
    outcome = res["outcome"][0] if res["outcome"] else None
    c3.metric("Negatives mentioning a return", pct(outcome["rate"]) if outcome else "-",
              help="Outcome (return intent), shown for context, not scored")
    if not res["factors"]:
        st.info("No factor reaches 10 complaints in this scope." if view == "score" else
                "No factor is over-represented here (over-index ≥ 2 with at least 10 "
                "complaints).")
        return
    df = frame(res["factors"])
    hbar(df[df["score"] > 0], "score", "factor_label", "Priority score (heuristic)",
         tooltip=tooltip("factor_label", "Factor"))
    st.dataframe(df[["factor_label", "k_neg", "rate", "share_pos", "excess_lb", "severity",
                     "impact", "over_index", "score"]],
                 hide_index=True, width="stretch", column_config=COLUMNS)


def show_top(res: dict, level: str) -> None:
    #Chart and table of a cross-scope ranking
    st.caption(f"{res['n_total']:,} matching issues (scope × factor), "
               f"showing the top {len(res['items'])}.")
    if not res["items"]:
        st.info("No issue matches these filters.")
        return
    df = frame(res["items"])
    short = df["scope_name"].fillna(df["scope_id"]).str.slice(0, 55)
    df["label"] = [f"{i}. {s} · {f}" for i, (s, f) in
                   enumerate(zip(short, df["factor_label"]), start=1)]
    tips = tooltip("label", "Issue") + [alt.Tooltip("brand:N", title="Brand"),
                                        alt.Tooltip("category:N", title="Category")]
    hbar(df, "score", "label", "Priority score (heuristic)", tooltip=tips)
    cols = ["scope_name", "brand", "category", "factor_label", "k_neg", "n_neg", "rate",
            "over_index", "score"]
    if level == "brand":
        cols.remove("brand")
        cols.remove("category")
    elif level == "category":
        cols.remove("brand")
        cols.remove("category")
    st.dataframe(df[cols], hide_index=True, width="stretch", column_config=COLUMNS)


# --------------------------------------------------------------------------- page

page_setup("Priorities", "Which issues to fix first: frequency × specificity × severity × "
                         "rating impact, from 1.09M reviews (no LLM).")
with st.expander("How the score works"):
    st.markdown(EXPLAIN)

tab_scope, tab_top = st.tabs(["By scope", "Rankings"])

with tab_scope:
    scope = scope_picker("prio", default="brand")
    view = st.radio("View", list(VIEWS), format_func=VIEWS.get, horizontal=True, key="prio_view")
    if scope is not None:
        if view == "specific" and not scope.is_scoped:
            st.info("The specific view compares a scope with its parent: choose a category, "
                    "brand or product.")
        else:
            res = call(get_client().priority, level=scope.level if scope.is_scoped else "global",
                       name=scope.name, view=view)
            if res:
                st.subheader(scope.label)
                show_scope(res, view)

with tab_top:
    c1, c2 = st.columns(2)
    level = c1.selectbox("Rank", list(LEVELS), format_func=LEVELS.get, key="top_level")
    flist = [f for f in (call(factors) or []) if f != "return_intent"]
    factor = c2.selectbox("Factor", [None] + flist, key="top_factor",
                          format_func=lambda f: "All factors" if f is None else factor_label(f))
    c3, c4 = st.columns(2)
    brand = category = None
    if level == "brand":
        st.caption("Brands span several categories: brand rankings use all their reviews, so "
                   "there is no category filter here. For one brand's factors, use the "
                   "By scope tab.")
    if level == "product":
        blist = [b["brand"] for b in (call(brands) or [])]
        brand = c3.selectbox("Brand", [None] + blist, key="top_brand",
                             format_func=lambda b: "All brands" if b is None else b)
    if level in ("product", "category"):
        clist = [c["category"] for c in (call(categories) or []) if c["n_reviews"] > 0]
        category = c4.selectbox("Category", [None] + clist, key="top_category",
                                format_func=lambda c: "All categories" if c is None else c)
    c5, c6 = st.columns([2, 1])
    view_top = c5.radio("View", list(VIEWS), format_func=VIEWS.get, horizontal=True,
                        key="top_view")
    limit = c6.slider("Rows", 5, 50, 15, key="top_limit")
    res = call(get_client().priority_top, level=level, factor=factor, brand=brand,
               category=category, view=view_top, limit=limit)
    if res:
        show_top(res, level)