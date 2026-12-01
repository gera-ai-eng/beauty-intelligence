"""Ask: RAG question answering with streaming (POST /ask/stream).

Event order from the API: meta (context reviews + code-computed statistics,
shown as soon as retrieval is done), token* (answer written live), then done
(citations, refusal, timings) or error (partial text kept). The last result is
kept in session_state: Streamlit reruns the script on every interaction, and
the answer must survive opening a citation or changing a dropdown.
"""
import time

import pandas as pd
import streamlit as st

from api_client import ApiError
from ui import (MODELS, call, factor_label, get_client, health, llm_ready, page_setup, pct,
                render_review, scope_picker, show_error, stars)

MAX_DISTANCE = 0.60
"""Retrieval refusal threshold of the API (search mode), shown for context."""
RESULT_KEY = "ask_result"


def md(text: str) -> str:
    #LLM text as Markdown, with $ escaped (Streamlit would render it as LaTeX)
    return text.replace("$", "\\$")


# --------------------------------------------------------------------------- rendering

def render_meta(meta: dict) -> None:
    #Code-computed statistics and the context reviews the model sees
    if meta.get("best_distance") is not None:
        st.caption(f"Best match distance {meta['best_distance']:.3f} "
                   f"(no answer above {MAX_DISTANCE:.2f})")
    stats = meta.get("stats") or []
    ranked = [s for s in stats if s["factor"] != "no_factor"]
    no_factor = next((s for s in stats if s["factor"] == "no_factor"), None)
    if ranked:
        with st.expander("Factor statistics (computed by code, not by the LLM)", expanded=True):
            df = pd.DataFrame(ranked)
            df["factor"] = df["factor"].map(factor_label)
            st.dataframe(
                df[["factor", "n", "share", "share_pos", "excess"]], hide_index=True,
                width="stretch",
                column_config={
                    "factor": "Factor", "n": "Negative reviews",
                    "share": st.column_config.NumberColumn("Share of negatives", format="percent"),
                    "share_pos": st.column_config.NumberColumn("Share of positives",
                                                               format="percent"),
                    "excess": st.column_config.NumberColumn("Excess", format="percent")})
            if no_factor:
                st.caption(f"No factor flagged: {no_factor['n']:,} negative reviews "
                           f"({pct(no_factor['share'])}); the model also reads some of them.")
    

def render_citations(citations: list[dict]) -> None:
    #One expander per cited review, with its full text
    if not citations:
        return
    st.markdown("**Cited reviews**")
    for c in citations:
        with st.expander(f"{c['label']} · {stars(int(c['rating']))} · "
                         f"{c['brand']}: {c['product_name']}"):
            st.markdown(md(c["text"]))


def render_result(res: dict) -> None:
    #Final view of a question: answer, citations, timings, then the evidence
    st.subheader("Answer")
    st.caption(f"{res['scope']} · {MODELS.get(res['model'], res['model'])} · "
               f"question: {res['question']}")

    ans = res.get("answer")
    if res.get("error"):
        err = res["error"]
        show_error(ApiError(err["status"], err["detail"]))
        if res.get("text") and not ans:
            st.markdown(md(res["text"]))
            st.caption("(partial answer, interrupted)")

    if ans:
        if ans["refused"]:
            why = ("no review is close enough to the question"
                   if ans["refusal_source"] == "retrieval" else "the model found the evidence "
                   "insufficient")
            st.info(f"Not enough evidence: {why}.")
            if ans["refusal_source"] == "llm":
                st.markdown(md(ans["text"]))
        else:
            st.markdown(md(ans["text"]))
        if ans["invalid_citations"]:
            st.warning("The model cited reviews that were not in its context: "
                       + ", ".join(ans["invalid_citations"]))
        render_citations(ans["citations"])

        parts = []
        if res.get("t_meta") is not None:
            parts.append(f"context ready {res['t_meta']:.1f} s")
        if res.get("t_first") is not None:
            parts.append(f"first token {res['t_first']:.1f} s")
        parts.append(f"total {res['t_total']:.1f} s")
        st.caption(f"Mode: {ans['mode']} · " + " · ".join(parts))

    if res.get("meta"):
        st.divider()
        render_meta(res["meta"])


# --------------------------------------------------------------------------- streaming

def run_stream(question: str, scope, model: str, mode: str, k: int, mmr: bool) -> dict:
    #Consume /ask/stream, updating placeholders live; return the result to keep
    res = {"question": question, "scope": scope.label, "model": model, "meta": None,
           "text": "", "answer": None, "error": None, "t_meta": None, "t_first": None}
    answer_ph = st.empty()
    meta_ph = st.empty()
    answer_ph.info("Retrieving reviews...")
    t0 = time.perf_counter()
    try:
        for ev in get_client().ask_stream(question, filters=scope.filters(), mode=mode,
                                          model=model, k=k, mmr=mmr):
            kind = ev.get("type")
            if kind == "meta":
                res["meta"], res["t_meta"] = ev, time.perf_counter() - t0
                with meta_ph.container():
                    render_meta(ev)
                answer_ph.info("Context ready. Waiting for the model (CPU: up to about a minute "
                               "with qwen, less with llama)...")
            elif kind == "token":
                if res["t_first"] is None:
                    res["t_first"] = time.perf_counter() - t0
                res["text"] += ev["text"]
                answer_ph.markdown(md(res["text"]) + " ▌")
            elif kind == "done":
                res["answer"] = ev["answer"]
            elif kind == "error":
                res["error"] = {"status": ev["status"], "detail": ev["detail"]}
    except ApiError as exc:
        res["error"] = {"status": exc.status, "detail": exc.detail}
    res["t_total"] = time.perf_counter() - t0
    answer_ph.empty()
    meta_ph.empty()
    return res


# --------------------------------------------------------------------------- page

page_setup("Ask", "Questions answered from the reviews by a local LLM; every claim should "
                  "cite a review [R1..Rn]. Statistics come from code, prose from the model.")

ready = llm_ready(health())
if not ready:
    st.warning("The LLM is not available (Ollama not running or a model is missing): "
               "questions are disabled. Profile, Search and Priorities still work.")

scope = scope_picker("ask", default="none")

with st.form("ask_form"):
    question = st.text_area("Question", max_chars=500, height=80,
                            placeholder="e.g. Does it leave a white cast? / "
                                        "What are the main complaints?")
    c1, c2 = st.columns(2)
    model = c1.radio("Model", list(MODELS), format_func=MODELS.get, horizontal=True)
    mode = c2.radio("Mode", ["auto", "search", "profile"], horizontal=True,
                    help="auto: overview questions on a scope use the complaint profile, "
                         "other questions use semantic search. profile needs a scope.")
    with st.expander("Retrieval options"):
        k = st.slider("Context reviews (search mode)", 3, 12, 8)
        mmr = st.checkbox("Diversify the context (MMR)")
    submitted = st.form_submit_button("Ask", type="primary", disabled=not ready)

if submitted:
    if scope is None:
        st.stop()
    if len(question.strip()) < 3:
        st.warning("Type a question (at least 3 characters).")
        st.stop()
    if mode == "profile" and not scope.is_scoped:
        st.warning("Mode 'profile' needs a scope: choose a category, brand or product.")
        st.stop()
    st.session_state[RESULT_KEY] = run_stream(question.strip(), scope, model, mode, k, mmr)

if RESULT_KEY in st.session_state:
    render_result(st.session_state[RESULT_KEY])