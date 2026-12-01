"""Shared Streamlit helpers: cached API client and lookups, errors, scope picker, charts.

Every page calls `page_setup()` first (it must be the first Streamlit call).
API calls go through `call()`, which shows ApiError messages consistently
(unreachable / 422 with suggestions / 503 / 504 / other) and returns None on
failure, so a page can stop cleanly with `st.stop()`.

The app talks to the API only (no import from src/). Chart rules (project):
one colour per model everywhere (qwen #257de0, llama #f47230); single-series
factor bars in teal #2a9d8f (validated on light and dark surfaces, distinct from
the model colours); one scale per chart; recessive grid; value labels on the
top bars only; a tooltip on every bar.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from api_client import ApiClient, ApiError

MODELS = {"qwen2.5:7b": "Quality: qwen2.5:7b (slower)",
          "llama3.2:3b": "Fast: llama3.2:3b"}
MODEL_COLORS = {"qwen2.5:7b": "#257de0", "llama3.2:3b": "#f47230"}
BAR_COLOR = "#2a9d8f"

FACTOR_LABELS = {
    "no_effect": "No effect", "condition_not_treated": "Condition not treated",
    "skin_reaction": "Skin reaction", "skin_type_mismatch": "Wrong skin type",
    "dryness": "Dryness", "texture": "Texture", "scent": "Scent",
    "value": "Value for money", "hype": "Hype / overrated", "color_finish": "Colour / finish",
    "packaging": "Packaging", "underfill": "Underfilled", "tool_defect": "Tool defect",
    "ethics_sustainability": "Ethics / sustainability", "reformulation": "Reformulation",
    "logistics": "Delivery / logistics", "return_intent": "Return intent",
    "no_factor": "No factor",
}
LEVEL_LABELS = {"none": "All reviews", "category": "Category", "brand": "Brand",
                "product": "Product"}
START_API = "uvicorn api.main:app --port 8000 --no-access-log"
_MD_SPECIAL = "\\`*_{}[]<>()#+-.!|$~"


# --------------------------------------------------------------------------- formatting

def factor_label(factor: str) -> str:
    #Readable factor name
    return FACTOR_LABELS.get(factor, factor.replace("_", " ").capitalize())


def pct(x: float | None, digits: int = 1) -> str:
    #0.254 -> '25.4%' (dash if missing)
    return "-" if x is None or pd.isna(x) else f"{100 * x:.{digits}f}%"


def stars(rating: int) -> str:
    #4 -> '★★★★☆'
    return "★" * rating + "☆" * (5 - rating)


def escape_md(text: str) -> str:
    #Escape Markdown / LaTeX characters so review text renders literally
    return "".join("\\" + ch if ch in _MD_SPECIAL else ch for ch in text)


# --------------------------------------------------------------------------- API access

@st.cache_resource(show_spinner=False)
def get_client() -> ApiClient:
    #One API client per Streamlit server process
    return ApiClient()


def show_error(exc: ApiError) -> None:
    #Display an ApiError with a message adapted to its status
    if exc.status == 0:
        st.error(f"{exc.detail}  \nStart it from the repo root: `{START_API}`")
    elif exc.status == 422:
        msg = f"Invalid input: {exc.detail}"
        if exc.suggestions:
            msg += "  \nDid you mean: " + ", ".join(exc.suggestions)
        st.warning(msg)
    elif exc.status == 503:
        st.warning(f"Service unavailable: {exc.detail}")
    elif exc.status == 504:
        st.warning(f"The LLM took too long: {exc.detail}")
    else:
        st.error(f"API error {exc}")


def call(fn: Callable[..., Any], *args, **kwargs) -> Any:
    #fn(*args, **kwargs), or None after showing the error if it raises ApiError
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        show_error(exc)
        return None


@st.cache_data(ttl=15, show_spinner=False)
def health() -> dict | None:
    #/health, refreshed every 15 s; None if the API is unreachable
    try:
        return get_client().health()
    except ApiError:
        return None


@st.cache_data(ttl=600, show_spinner=False)
def brands() -> list[dict]:
    #All brands (cached 10 min)
    return get_client().brands()


@st.cache_data(ttl=600, show_spinner=False)
def categories() -> list[dict]:
    #All categories (cached 10 min)
    return get_client().categories()


@st.cache_data(ttl=600, show_spinner=False)
def products(brand: str) -> list[dict]:
    #Products of a brand, most reviewed first (cached 10 min)
    return sorted(get_client().products(brand=brand), key=lambda p: -p["n_reviews"])


@st.cache_data(ttl=600, show_spinner=False)
def factors() -> list[str]:
    #Lexicon-v2 factor names (cached 10 min)
    return get_client().factors()


def llm_ready(h: dict | None) -> bool:
    #True if Ollama answers and both exposed models are installed
    return bool(h and h["ollama_ok"] and not h["missing_models"])


# --------------------------------------------------------------------------- layout

def sidebar_status() -> None:
    #API / LLM / priority / prewarm status in the sidebar (icon + label, never colour alone)
    h = health()
    with st.sidebar:
        st.subheader("API status")
        if h is None:
            st.error(f"API unreachable at {get_client().base_url}  \n`{START_API}`")
            return
        st.markdown("✅ **ok**" if h["status"] == "ok" else "⚠️ **degraded**")
        if llm_ready(h):
            st.caption("LLM: ready")
        elif not h["ollama_ok"]:
            st.caption("LLM: Ollama not reachable (questions disabled)")
        else:
            st.caption("LLM: missing models " + ", ".join(h["missing_models"]))
        if h["chroma_docs"]:
            st.caption(f"Search index: {h['chroma_docs']:,} reviews")
        st.caption("Priority scores: " + ("loaded" if h["priority_ok"] else "not computed"))
        pw = h.get("prewarm") or {}
        if pw.get("running") and pw.get("total"):
            st.progress(pw["done"] / pw["total"],
                        text=f"Prewarming category profiles {pw['done']}/{pw['total']}")


def page_setup(title: str, caption: str | None = None) -> None:
    #Page config, title and sidebar status. Must be the first call of every page
    st.set_page_config(page_title=f"{title} · Beauty Intelligence", layout="wide")
    st.title(title)
    if caption:
        st.caption(caption)
    sidebar_status()


# --------------------------------------------------------------------------- scope picker

@dataclass(frozen=True)
class Scope:
    """A scope chosen in the UI; `name` is the category, brand or product_id."""

    level: str = "none"
    name: str | None = None
    label: str = "All reviews"

    @property
    def is_scoped(self) -> bool:
        #True for category / brand / product
        return self.level != "none"

    def filters(self) -> dict[str, str]:
        #API scope fields (product_id / brand / category)
        key = {"product": "product_id", "brand": "brand", "category": "category"}.get(self.level)
        return {key: self.name} if key else {}


def scope_picker(key: str, levels: Sequence[str] = ("none", "category", "brand", "product"),
                 default: str = "brand") -> Scope | None:
    #Level radio + dropdown(s); product = brand then product. None if a lookup failed
    levels = list(levels)
    level = st.radio("Scope", levels, format_func=LEVEL_LABELS.get, horizontal=True,
                     index=levels.index(default) if default in levels else 0,
                     key=f"{key}_level")
    if level == "none":
        return Scope()
    if level == "category":
        cats = call(categories)
        if not cats:
            return None
        cats = [c for c in cats if c["n_reviews"] > 0]
        c = st.selectbox("Category", cats, key=f"{key}_category",
                         format_func=lambda c: f"{c['category']} ({c['n_reviews']:,} reviews)")
        return Scope("category", c["category"], c["category"])

    blist = call(brands)
    if not blist:
        return None
    b = st.selectbox("Brand", blist, key=f"{key}_brand",
                     format_func=lambda b: f"{b['brand']} ({b['n_products']} products)")
    if level == "brand":
        return Scope("brand", b["brand"], b["brand"])
    plist = call(products, b["brand"])
    if not plist:
        return None
    p = st.selectbox("Product", plist, key=f"{key}_product",
                     format_func=lambda p: f"{p['product_name']} ({p['n_reviews']:,} reviews)")
    return Scope("product", p["product_id"], f"{p['product_name']} ({b['brand']})")


# --------------------------------------------------------------------------- reviews & charts

def render_review(r: dict, show_product: bool = True) -> None:
    #One review card: label, stars, brand / product, year, text, factors
    with st.container(border=True):
        head = [f"**{r['label']}**"] if r.get("label") else []
        head.append(stars(int(r["rating"])))
        if show_product:
            head.append(escape_md(f"{r['brand']}: {r['product_name']}"))
        if r.get("year"):
            head.append(str(r["year"]))
        st.markdown(" · ".join(head))
        st.markdown(escape_md(r["text"]))
        if r.get("factors"):
            st.caption("Factors: " + ", ".join(factor_label(f) for f in r["factors"]))


def text_color() -> str:
    #Text ink for chart labels, following the active Streamlit theme (mid grey if unknown)
    try:
        theme = st.context.theme.type
    except Exception:
        theme = None
    return {"dark": "#FAFAFA", "light": "#31333F"}.get(theme, "#888888")


def hbar(df: pd.DataFrame, value: str, label: str, title: str, fmt: str = ".2f",
         tooltip: list | None = None, label_top: int = 5) -> None:
    """Single-series horizontal bars, largest first (teal, tooltip, labels on top bars).

    The order is computed in pandas and passed explicitly: with a filtered text
    layer, Vega-Lite cannot sort a layered chart by value and falls back to
    alphabetical order. The x domain gets 15% headroom so value labels fit.
    """
    if df.empty:
        st.info("Nothing to show for this selection.")
        return
    d = df.sort_values(value, ascending=False, kind="stable").reset_index(drop=True)
    d["rank_"] = range(1, len(d) + 1)
    xmax = float(d[value].max()) or 1.0
    base = alt.Chart(d).encode(
        y=alt.Y(f"{label}:N", sort=d[label].tolist(), title=None,
                axis=alt.Axis(labelLimit=320, ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=[0, xmax * 1.15], nice=False),
                axis=alt.Axis(gridOpacity=0.2, domain=False, ticks=False, tickCount=5,
                              format=fmt)),
        tooltip=tooltip or [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=fmt)],
    )
    bars = base.mark_bar(color=BAR_COLOR, cornerRadiusEnd=4, size=16)
    text = (base.transform_filter(alt.datum.rank_ <= label_top)
                .mark_text(align="left", dx=4, color=text_color())
                .encode(text=alt.Text(f"{value}:Q", format=fmt)))
    chart = (bars + text).properties(height=max(120, 28 * len(d) + 40)).configure_view(stroke=None)
    st.altair_chart(chart, width="stretch")