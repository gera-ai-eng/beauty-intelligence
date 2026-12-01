"""Shared API state and dependencies, built once at startup.

- Catalog: products / brands / categories read ONCE from DuckDB, then the
  connection is closed (no file lock on beauty.duckdb while the API runs, no
  connection shared across threads). Product counts use all displayed reviews
  (product-level view); brand / category review counts use canonical reviews
  only (cross-product rule, step 4); n_products comes from all reviews so that
  products whose reviews are all syndicated copies are not dropped.
- Scope validation: exact match, else case-insensitive match (corrected to the
  stored spelling), else InputError with suggestions (substring + difflib).
- Profile cache: thread-safe LRU keyed by the deduplicated Filters, shared by
  /profile and the profile mode of /ask (same per_factor as the RAG prompt).
- Priority scores: table priority_scores (src/priority/score.py) read ONCE and
  held in memory; None if not computed (priority endpoints -> 503).
- Prewarm: daemon thread filling the profile cache with the category profiles
  (largest first) after startup; disabled with BI_PREWARM=0.
- LLM slot: one generation at a time on CPU (threading.Semaphore, since sync
  endpoints and sync stream generators run in Starlette's thread pool);
  LLMBusy after LLM_QUEUE_TIMEOUT_S.
"""
import difflib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import duckdb
import pandas as pd
from fastapi import Request
from pydantic import ValidationError

from api.schemas import (ALLOWED_MODELS, BrandOut, CategoryOut, FactorPriorityOut, HealthOut,
                         ProductOut, ScopeIn)
from src.config import DB_PATH
from src.rag.generate import (PROFILE_PER_FACTOR, QUALITY_MODEL, RAG, OllamaError,
                              ollama_models)
from src.rag.retrieve import Filters, Profile, Retriever, default_dedup

log = logging.getLogger("bi.api")

PROFILE_CACHE_SIZE = 64
LLM_QUEUE_TIMEOUT_S = 60.0

PRIORITY_TABLE = "priority_scores"
SPECIFIC_MIN_OVER_INDEX = 2.0
PRIORITY_COLS = list(FactorPriorityOut.model_fields)
PREWARM_SKIP = frozenset({"Mini Size", "Shop by Concern"})
"""Navigation / format categories, not product types: not prewarmed."""

PRODUCTS_SQL = """
SELECT product_id,
       any_value(product_name)       AS product_name,
       any_value(brand_name)         AS brand,
       any_value(secondary_category) AS category,
       count(*)                      AS n_reviews
FROM reviews_clean
GROUP BY product_id
ORDER BY brand, product_name
"""

GROUP_SQL = """
WITH p AS (
    SELECT {col} AS name, count(DISTINCT product_id) AS n_products
    FROM reviews_clean
    GROUP BY {col}
), r AS (
    SELECT {col} AS name, count(*) AS n_reviews
    FROM reviews_canonical
    GROUP BY {col}
)
SELECT p.name, p.n_products, coalesce(r.n_reviews, 0) AS n_reviews
FROM p LEFT JOIN r USING (name)
WHERE p.name IS NOT NULL
ORDER BY p.name
"""


class InputError(Exception):
    """Invalid input that passed schema validation (unknown scope, factor...) -> 422"""

    def __init__(self, detail: str, suggestions: list[str] | None = None):
        #Keep a user-facing message and optional close valid names
        super().__init__(detail)
        self.detail = detail
        self.suggestions = suggestions or []


class LLMBusy(Exception):
    """The LLM slot was not free within the queue timeout -> 503"""


class PriorityUnavailable(Exception):
    """priority_scores was not loaded (table not computed) -> 503"""


# --------------------------------------------------------------------------- catalog

@dataclass
class Catalog:
    """Products, brands and categories for lookups and scope validation"""

    products: list[ProductOut]
    brands: list[BrandOut]
    categories: list[CategoryOut]
    product_ids: set[str] = field(init=False)
    brand_lookup: dict[str, str] = field(init=False)
    category_lookup: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        #Build the lookup tables (casefolded name -> stored spelling)
        self.product_ids = {p.product_id for p in self.products}
        self.brand_lookup = {b.brand.casefold(): b.brand for b in self.brands}
        self.category_lookup = {c.category.casefold(): c.category for c in self.categories}


def load_catalog(db_path=DB_PATH) -> Catalog:
    #Read the catalog from DuckDB (read-only) and close the connection
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        products = [ProductOut(product_id=r[0], product_name=r[1], brand=r[2], category=r[3],
                               n_reviews=r[4]) for r in con.execute(PRODUCTS_SQL).fetchall()]
        brands = [BrandOut(brand=r[0], n_products=r[1], n_reviews=r[2])
                  for r in con.execute(GROUP_SQL.format(col="brand_name")).fetchall()]
        categories = [CategoryOut(category=r[0], n_products=r[1], n_reviews=r[2])
                      for r in con.execute(GROUP_SQL.format(col="secondary_category")).fetchall()]
    finally:
        con.close()
    return Catalog(products, brands, categories)


def _resolve(value: str, lookup: dict[str, str], what: str) -> str:
    #Stored spelling of `value` (case-insensitive), else InputError with suggestions
    key = value.casefold()
    if key in lookup:
        return lookup[key]
    contains = [name for k, name in lookup.items() if key in k]
    close = [lookup[k] for k in difflib.get_close_matches(key, list(lookup), n=5, cutoff=0.6)]
    suggestions = list(dict.fromkeys(contains + close))[:5]
    raise InputError(f"unknown {what} {value!r}", suggestions)


def validate_filters[T: ScopeIn](f: T, state: "AppState") -> T:
    #Check scope names (and factors if present) against the data; return a corrected copy
    cat = state.catalog
    update: dict = {}
    if f.product_id:
        pid = f.product_id.upper()
        if pid not in cat.product_ids:
            raise InputError(f"unknown product_id {f.product_id!r}; see /products")
        update["product_id"] = pid
    if f.brand:
        update["brand"] = _resolve(f.brand, cat.brand_lookup, "brand")
    if f.category:
        update["category"] = _resolve(f.category, cat.category_lookup, "category")
    unknown = [x for x in getattr(f, "factors", []) if x not in state.factor_names]
    if unknown:
        close = [m for x in unknown
                 for m in difflib.get_close_matches(x, state.factor_names, n=3, cutoff=0.6)]
        raise InputError(f"unknown factor(s) {unknown}", close or list(state.factor_names))
    return f.model_copy(update=update)


# --------------------------------------------------------------------------- profile cache

class ProfileCache:
    """Thread-safe LRU cache of complaint profiles"""

    def __init__(self, maxsize: int = PROFILE_CACHE_SIZE):
        #Empty cache holding at most `maxsize` profiles
        self.maxsize = maxsize
        self.hits = 0
        self.misses = 0
        self._data: OrderedDict[Filters, Profile] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_compute(self, key: Filters,
                       compute: Callable[[], Profile]) -> tuple[Profile, bool]:
        #(profile, cached). Computed outside the lock (slow Chroma call)
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key], True
        prof = compute()
        with self._lock:
            self._data[key] = prof
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)
            self.misses += 1
        return prof, False

    def __len__(self) -> int:
        #Number of cached profiles
        return len(self._data)


class CachedRAG(RAG):
    """RAG whose profiles go through the shared ProfileCache"""

    def __init__(self, retriever: Retriever, model: str, cache: ProfileCache):
        #Reuse the loaded Retriever; profiles are cached in `cache`
        super().__init__(retriever=retriever, model=model)
        self.cache = cache

    def profile_with_flag(self, filters: Filters) -> tuple[Profile, bool]:
        #(profile, cached) for a scope, keyed by the deduplicated filters
        key = default_dedup(filters)
        return self.cache.get_or_compute(
            key, lambda: self.retriever.profile(key, per_factor=PROFILE_PER_FACTOR))

    def get_profile(self, filters: Filters) -> Profile:
        #Cached profile (used by RAG.prepare in profile mode)
        return self.profile_with_flag(filters)[0]


# --------------------------------------------------------------------------- priority scores

@dataclass
class PriorityTable:
    """Precomputed priority scores (src/priority/score.py), held in memory"""

    df: pd.DataFrame

    def __len__(self) -> int:
        #Number of (scope, factor) rows
        return len(self.df)

    def scope(self, level: str, scope_id: str) -> pd.DataFrame:
        #All factor rows of one scope (empty if the scope has no row)
        d = self.df
        return d[(d["level"] == level) & (d["scope_id"] == scope_id)]

    def top(self, level: str, view: str, factor: str | None = None, brand: str | None = None,
            category: str | None = None) -> pd.DataFrame:
        #Rows of a level, filtered, kept by the view and sorted by score
        d = self.df[self.df["level"] == level]
        if factor:
            d = d[d["factor"] == factor]
        if brand:
            d = d[d["brand"] == brand]
        if category:
            d = d[d["category"] == category]
        return apply_view(d, view)


def apply_view(rows: pd.DataFrame, view: str) -> pd.DataFrame:
    #Scored rows, best score first; 'specific' also requires over_index >= 2
    keep = rows["score"].notna()
    if view == "specific":
        keep &= rows["over_index"] >= SPECIFIC_MIN_OVER_INDEX
    return rows[keep].sort_values("score", ascending=False, kind="stable")


def priority_records(rows: pd.DataFrame) -> list[FactorPriorityOut]:
    #Response rows (NaN -> null, numpy types -> Python types)
    data = json.loads(rows[PRIORITY_COLS].to_json(orient="records", double_precision=6))
    return [FactorPriorityOut(**r) for r in data]


def load_priority(db_path=DB_PATH) -> PriorityTable | None:
    #Read priority_scores (read-only, connection closed); None if not computed yet
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        exists = con.execute("SELECT count(*) FROM information_schema.tables "
                             "WHERE table_name = ?", [PRIORITY_TABLE]).fetchone()[0]
        if not exists:
            log.warning("table %s missing: run python -m src.priority.score", PRIORITY_TABLE)
            return None
        df = con.execute(f"SELECT * FROM {PRIORITY_TABLE}").df()
    finally:
        con.close()
    return PriorityTable(df)


def get_priority(state: "AppState") -> PriorityTable:
    #The loaded priority table, else PriorityUnavailable (503)
    if state.priority is None:
        raise PriorityUnavailable("priority scores not computed: run python -m src.priority.score")
    return state.priority


def resolve_priority_scope(level: str, name: str | None, state: "AppState") -> str:
    #scope_id of the requested scope (validated, stored spelling); 'all' for global
    if level == "global":
        return "all"
    if not name:
        raise InputError(f"level {level!r} needs a name (product_id, brand or category)")
    key = {"product": "product_id", "brand": "brand", "category": "category"}[level]
    try:
        scope = ScopeIn(**{key: name})
    except ValidationError:
        raise InputError(f"invalid {key} {name!r}")
    return getattr(validate_filters(scope, state), key)


def validate_top_filters(level: str, factor: str | None, brand: str | None,
                         category: str | None, state: "AppState") -> dict[str, str]:
    #Check /priority/top filters against the level and the data; corrected values
    out: dict[str, str] = {}
    if factor:
        if factor not in state.factor_names:
            close = difflib.get_close_matches(factor, state.factor_names, n=3, cutoff=0.6)
            raise InputError(f"unknown factor {factor!r}", close or list(state.factor_names))
        out["factor"] = factor
    if brand:
        if level not in ("product", "brand"):
            raise InputError(f"filter 'brand' only applies to levels product and brand")
        out["brand"] = _resolve(brand, state.catalog.brand_lookup, "brand")
    if category:
        if level not in ("product", "category"):
            raise InputError(f"filter 'category' only applies to levels product and category")
        out["category"] = _resolve(category, state.catalog.category_lookup, "category")
    return out


# --------------------------------------------------------------------------- prewarm

@dataclass
class PrewarmStatus:
    """Progress of the background category-profile prewarm (shown by /health)"""

    total: int = 0
    done: int = 0
    failed: int = 0
    running: bool = False

    def as_dict(self) -> dict[str, int | bool]:
        #Plain dict for HealthOut
        return {"total": self.total, "done": self.done, "failed": self.failed,
                "running": self.running}


def prewarm_categories(state: "AppState") -> None:
    """Compute every category profile into the cache, largest category first.

    Uses the same key as /profile and /ask (default_dedup of a category-only
    Filters), so a prewarmed category answers from the cache. Failures are
    logged by exception type and do not stop the loop"""
    cats = sorted((c for c in state.catalog.categories if c.category not in PREWARM_SKIP),
                  key=lambda c: c.n_reviews, reverse=True)
    st = state.prewarm
    st.total, st.done, st.failed, st.running = len(cats), 0, 0, True
    t0 = time.perf_counter()
    for c in cats:
        try:
            state.rag.profile_with_flag(Filters(category=c.category))
            st.done += 1
        except Exception as exc:
            st.failed += 1
            log.warning("prewarm %s failed: %s", c.category, type(exc).__name__)
    st.running = False
    log.info("prewarm done: %d/%d category profiles in %.1f s", st.done, st.total,
             time.perf_counter() - t0)


def start_prewarm(state: "AppState") -> threading.Thread | None:
    """Start prewarm_categories in a daemon thread (never blocks startup or shutdown).

    Disabled when the environment variable BI_PREWARM is "0" (tests)"""
    if os.environ.get("BI_PREWARM", "1") == "0":
        log.info("prewarm disabled (BI_PREWARM=0)")
        return None
    thread = threading.Thread(target=prewarm_categories, args=(state,), daemon=True,
                              name="prewarm")
    thread.start()
    return thread


# --------------------------------------------------------------------------- app state

@dataclass
class AppState:
    """Everything the endpoints share; built once by the lifespan"""

    rag: CachedRAG
    catalog: Catalog
    llm_lock: threading.Semaphore = field(default_factory=lambda: threading.Semaphore(1))
    llm_queue_timeout: float = LLM_QUEUE_TIMEOUT_S
    priority: PriorityTable | None = None
    prewarm: PrewarmStatus = field(default_factory=PrewarmStatus)

    @property
    def retriever(self) -> Retriever:
        #The loaded Retriever (MiniLM + Chroma collection)
        return self.rag.retriever

    @property
    def factor_names(self) -> list[str]:
        #Lexicon-v2 factor names present in the index metadata
        return self.retriever.factor_names


def build_state(cache_size: int = PROFILE_CACHE_SIZE) -> AppState:
    #Load catalog, priority scores, encoder and collection (called once at startup)
    t0 = time.perf_counter()
    catalog = load_catalog()
    priority = load_priority()
    retriever = Retriever()
    state = AppState(CachedRAG(retriever, QUALITY_MODEL, ProfileCache(cache_size)), catalog,
                     priority=priority)
    log.info("state ready in %.1f s: %d products, %d brands, %d categories, %d factors, "
             "%s priority rows", time.perf_counter() - t0, len(catalog.products),
             len(catalog.brands), len(catalog.categories), len(state.factor_names),
             "no" if priority is None else f"{len(priority):,}")
    return state


def get_state(request: Request) -> AppState:
    #FastAPI dependency: the state stored on the app by the lifespan
    return request.app.state.bi


@contextmanager
def llm_slot(state: AppState, timeout: float | None = None) -> Iterator[None]:
    #Hold the single LLM slot; LLMBusy if not free within `timeout` seconds
    wait = state.llm_queue_timeout if timeout is None else timeout
    if not state.llm_lock.acquire(timeout=wait):
        raise LLMBusy(f"the LLM is busy with another request (waited {wait:.1f} s)")
    try:
        yield
    finally:
        state.llm_lock.release()


def check_health(state: AppState) -> HealthOut:
    #Probe Chroma, the catalog, the priority table and Ollama; never raises
    details: dict[str, str] = {}
    try:
        chroma_docs = state.retriever.col.count()
        chroma_ok = chroma_docs > 0
    except Exception as exc:
        chroma_docs, chroma_ok = None, False
        details["chroma"] = type(exc).__name__
    duckdb_ok = bool(state.catalog.products)
    priority_rows = None if state.priority is None else len(state.priority)
    priority_ok = bool(priority_rows)
    if not priority_ok:
        details["priority"] = "run python -m src.priority.score"
    try:
        models = ollama_models()
        ollama_ok = True
    except OllamaError as exc:
        models, ollama_ok = [], False
        details["ollama"] = str(exc)
    missing = [m for m in ALLOWED_MODELS if m not in models] if ollama_ok else list(ALLOWED_MODELS)
    ok = chroma_ok and duckdb_ok and priority_ok and ollama_ok and not missing
    return HealthOut(status="ok" if ok else "degraded", chroma_ok=chroma_ok,
                     chroma_docs=chroma_docs, duckdb_ok=duckdb_ok, ollama_ok=ollama_ok,
                     ollama_models=models, missing_models=missing, priority_ok=priority_ok,
                     priority_rows=priority_rows, prewarm=state.prewarm.as_dict(),
                     details=details)