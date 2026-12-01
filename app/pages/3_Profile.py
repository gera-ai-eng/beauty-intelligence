"""Profile: complaint profile of a scope (POST /profile, no LLM).

Factor shares among in-scope negatives versus positives (ranked by excess, or
by raw share when the scope has fewer than 10 positives), typical reviews
closest to each factor centroid, and the no-factor group. Category profiles
are prewarmed by the API; brand / product profiles are cached after the first
call.

The statistics come from the search index (all negatives and 3 stars, positives
capped at 20 per product), the Priorities page from all reviews: shares can
differ slightly, which is stated on the page.
"""
import altair as alt
import pandas as pd
import streamlit as st

from ui import call, factor_label, get_client, hbar, page_setup, pct, render_review, scope_picker

page_setup("Profile", "What a product, brand or category is criticised for, with typical "
                      "reviews per factor (no LLM, statistics computed by code).")

scope = scope_picker("profile", levels=("category", "brand", "product"), default="brand")

if scope is not None:
    with st.spinner("Computing the profile (first time for a brand: a few seconds)..."):
        prof = call(get_client().profile, **scope.filters())
    if prof:
        st.subheader(scope.label)
        by_excess = prof["ranking"] == "excess"
        c1, c2, c3 = st.columns(3)
        c1.metric("Negative reviews (1-2★)", f"{prof['n_docs']:,}")
        c2.metric("Positive reviews in the index", f"{prof['n_pos']:,}")
        c3.metric("Factors ranked by", "excess vs positives" if by_excess else "raw share")
        st.caption(("cached" if prof["cached"] else "computed") + f" in {prof['timing_ms']:,.0f} ms"
                   + (" · fewer than 10 positives: ranked by raw share" if not by_excess else ""))
        if prof["truncated"]:
            st.caption("The profile was computed on a truncated set of reviews (retrieval cap).")

        if prof["factors"]:
            df = pd.DataFrame([{k: f[k] for k in ("factor", "n", "share", "share_pos", "excess")}
                               for f in prof["factors"]])
            df["factor_label"] = df["factor"].map(factor_label)
            value = "excess" if by_excess else "share"
            title = ("Share of negatives minus share of positives" if by_excess
                     else "Share of negative reviews")
            hbar(df, value, "factor_label", title, fmt=".1%",
                 tooltip=[alt.Tooltip("factor_label:N", title="Factor"),
                          alt.Tooltip("n:Q", title="Negative reviews", format=","),
                          alt.Tooltip("share:Q", title="Share of negatives", format=".1%"),
                          alt.Tooltip("share_pos:Q", title="Share of positives", format=".1%"),
                          alt.Tooltip("excess:Q", title="Excess", format=".1%")])
        else:
            st.info("No factor found among the negative reviews of this scope.")
        st.caption("Profile statistics come from the search index (positives capped at 20 per "
                   "product); the Priorities page uses all reviews, so shares can differ slightly.")

        st.markdown("#### Typical reviews per factor")
        show_product = scope.level != "product"
        for f in prof["factors"]:
            label = (f"{factor_label(f['factor'])} · {f['n']:,} reviews · {pct(f['share'])} of "
                     f"negatives" + (f" (positives {pct(f['share_pos'])})"
                                     if f.get("share_pos") is not None else ""))
            with st.expander(label):
                for r in f["examples"]:
                    render_review(r, show_product=show_product)
        nf = prof["no_factor"]
        with st.expander(f"No factor flagged · {nf['n']:,} reviews · {pct(nf['share'])} of "
                         f"negatives"):
            st.caption("Negative reviews where the lexicon finds no factor: read them to spot "
                       "complaints the lexicon misses.")
            for r in nf["examples"]:
                render_review(r, show_product=show_product)