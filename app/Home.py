"""Home page: what the app does, API status and the global top complaint drivers."""
import altair as alt
import pandas as pd
import streamlit as st

from ui import call, factor_label, get_client, hbar, llm_ready, page_setup

page_setup("Beauty Intelligence",
           "Product & consumer insights from 1.09M Sephora skincare reviews (local, CPU only)")

st.markdown(
    "- **Ask**: question answering over the reviews (local LLM, answers cite the reviews).\n"
    "- **Priorities**: which issues to fix first, by product, brand or category.\n"
    "- **Profile**: complaint profile of a scope, with typical reviews per factor.\n"
    "- **Search**: semantic search over the reviews (no LLM).")

h = call(get_client().health)
if h is None:
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Reviews in the search index", f"{h['chroma_docs']:,}" if h["chroma_docs"] else "-")
c2.metric("Priority rows (scope x factor)",
          f"{h['priority_rows']:,}" if h["priority_rows"] else "not computed")
c3.metric("LLM", "ready" if llm_ready(h) else "unavailable")

st.subheader("Top complaint drivers, all brands")
prio = call(get_client().priority, level="global")
if prio:
    st.caption(f"{prio['n_neg']:,} negative reviews (1-2 stars), canonical copies only")
    df = pd.DataFrame(prio["factors"])
    df = df[df["score"] > 0].assign(factor_label=lambda d: d["factor"].map(factor_label))
    hbar(df, "score", "factor_label", "Priority score (heuristic)",
         tooltip=[alt.Tooltip("factor_label:N", title="Factor"),
                  alt.Tooltip("score:Q", title="Score", format=".2f"),
                  alt.Tooltip("k_neg:Q", title="Negative reviews", format=","),
                  alt.Tooltip("rate:Q", title="Share of negatives", format=".1%"),
                  alt.Tooltip("share_pos:Q", title="Share of positives", format=".1%"),
                  alt.Tooltip("severity:Q", title="Severity", format=".2f"),
                  alt.Tooltip("impact:Q", title="Rating impact", format=".2f")])
    st.caption("Score = complaint rate specific to negatives (vs positives, Wilson lower "
               "bound) x ln(1 + complaint count) x severity (1-star share) x rating impact. "
               "Heuristic, for ranking only. Factors mentioned as often in positive reviews "
               "(e.g. scent) score 0.")