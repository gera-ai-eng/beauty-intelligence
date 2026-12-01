"""Search: semantic search over the reviews with metadata filters (POST /search, no LLM).

Filters left at their default (ratings 1-5, all years, no polarity / factor) are
not sent, so the API receives a minimal request. Each hit shows its cosine
distance; /ask refuses to answer in search mode when the best distance is above
0.60, which helps understand a refusal.
"""
import streamlit as st

from ui import (call, factor_label, factors, get_client, page_setup, render_review,
                scope_picker)

MAX_DISTANCE = 0.60
YEARS = (2008, 2023)
POLARITIES = ["negative", "neutral", "positive"]

page_setup("Search", "Semantic search over 236k indexed reviews (MiniLM embeddings, "
                     "Chroma), with metadata filters. No LLM.")

scope = scope_picker("search", default="none")

with st.form("search_form"):
    query = st.text_input("Search", max_chars=500,
                          placeholder="e.g. pilling under makeup / smells like sunscreen")
    c1, c2 = st.columns(2)
    polarity = c1.multiselect("Polarity", POLARITIES,
                              help="negative = 1-2★, neutral = 3★, positive = 4-5★; "
                                   "empty = all")
    rating = c2.slider("Rating", 1, 5, (1, 5))
    flist = [f for f in (call(factors) or [])]
    chosen = st.multiselect("Factors (all required)", flist, max_selections=5,
                            format_func=factor_label,
                            help="Lexicon-v2 factors: a factor is a topic mention, not "
                                 "necessarily a complaint; combine with polarity.")
    c3, c4, c5 = st.columns([2, 1, 1])
    years = c3.slider("Years", *YEARS, YEARS)
    k = c4.slider("Results", 1, 20, 8)
    mmr = c5.checkbox("Diversify (MMR)")
    submitted = st.form_submit_button("Search", type="primary")

if submitted and scope is not None:
    if len(query.strip()) < 3:
        st.warning("Type at least 3 characters.")
    else:
        filters = {**scope.filters(), "polarity": polarity, "factors": chosen}
        if rating != (1, 5):
            filters.update(min_rating=rating[0], max_rating=rating[1])
        if years != YEARS:
            filters.update(year_from=years[0], year_to=years[1])
        res = call(get_client().search, query.strip(), filters=filters, k=k, mmr=mmr)
        if res:
            best = res["best_distance"]
            st.caption(f"{res['n_hits']} results in {res['timing_ms']:,.0f} ms"
                       + (f" · best distance {best:.3f} (/ask answers only below "
                          f"{MAX_DISTANCE:.2f})" if best is not None else ""))
            if not res["hits"]:
                st.info("No review matches these filters.")
            for i, hit in enumerate(res["hits"], start=1):
                st.caption(f"#{i} · distance {hit['distance']:.3f}")
                render_review(hit, show_product=scope.level != "product")