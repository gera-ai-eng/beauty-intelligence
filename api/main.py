"""BI REST API: retrieval, complaint profiles and RAG answers.

Run from the repo root:  uvicorn api.main:app --port 8000   (docs: /docs)

The heavy state (MiniLM + Chroma + catalog) is built once by the lifespan;
`create_app(state_factory)` lets tests inject a fake state. Every error body
has the ErrorOut shape {detail, suggestions}; 500s never expose internals
(tracebacks stay in the local console, no local paths in responses).

Status codes: 422 invalid input (with suggestions for unknown names),
503 LLM busy or Ollama unreachable, 504 Ollama timeout, 502 other Ollama error.
/ask/stream returns NDJSON events (meta, token*, done | error); errors after
the stream has started are sent as an `error` event carrying the status code.

/priority and /priority/top serve the precomputed heuristic priority score
(src/priority/score.py), 503 if it was not computed. Category profiles are
prewarmed in a daemon thread after startup (BI_PREWARM=0 disables it).

HF_HUB_OFFLINE=1 is set before any import: MiniLM is loaded from the local
cache, no network call at startup (override with HF_HUB_OFFLINE=0 if the
model must be downloaded once).
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from api.deps import (AppState, InputError, LLMBusy, PriorityUnavailable, apply_view,
                      build_state, check_health, get_priority, get_state, llm_slot,
                      priority_records, resolve_priority_scope, start_prewarm,
                      validate_filters, validate_top_filters)
from api.schemas import (AnswerOut, AskRequest, BrandOut, CategoryOut, DoneEvent, ErrorEvent,
                         ErrorOut, HealthOut, MetaEvent, PriorityLevel, PriorityOut,
                         PriorityTopOut, PriorityView, ProductOut, ProfileOut,
                         ProfileRequest, ReviewOut, ScopeIn, SearchOut, SearchRequest,
                         TokenEvent)

from src.rag.generate import OllamaError, OllamaTimeout, OllamaUnavailable, Prepared

log = logging.getLogger("bi.api")

API_VERSION = "0.6.0"
ERRORS = {422: {"model": ErrorOut}, 500: {"model": ErrorOut}}
LLM_ERRORS = {**ERRORS, 502: {"model": ErrorOut}, 503: {"model": ErrorOut},
              504: {"model": ErrorOut}}
PRIORITY_ERRORS = {**ERRORS, 503: {"model": ErrorOut}}

router = APIRouter()
StateDep = Annotated[AppState, Depends(get_state)]


# --------------------------------------------------------------------------- helpers

def ollama_status(exc: OllamaError) -> int:
    #HTTP status for an Ollama failure
    if isinstance(exc, OllamaUnavailable):
        return 503
    if isinstance(exc, OllamaTimeout):
        return 504
    return 502


def ollama_detail(exc: OllamaError) -> str:
    #User-facing message for an Ollama failure
    hint = " (is Ollama running?)" if isinstance(exc, OllamaUnavailable) else ""
    return f"{exc}{hint}"


def error_response(status: int, detail: str, suggestions: list[str] | None = None) -> JSONResponse:
    #JSON error body with the ErrorOut shape
    body = ErrorOut(detail=detail, suggestions=suggestions or [])
    return JSONResponse(status_code=status, content=body.model_dump())


def ndjson(event: BaseModel) -> bytes:
    #One NDJSON line
    return (event.model_dump_json() + "\n").encode("utf-8")


def prepare_question(req: AskRequest, state: AppState) -> Prepared:
    #Validate the scope and run retrieval + prompt building (outside the LLM slot)
    f = validate_filters(req.filters, state)
    if req.mode == "profile" and not f.is_scoped:
        raise InputError("mode 'profile' needs a scope: product_id, brand or category")
    return state.rag.prepare(req.question, f.to_filters(), mode=req.mode, k=req.k,
                             mmr=req.mmr, model=req.model)


# --------------------------------------------------------------------------- endpoints

@router.get("/health", response_model=HealthOut, tags=["meta"])
def health(state: StateDep) -> HealthOut:
    #Status of Chroma, the catalog and Ollama (always 200; see `status`)
    return check_health(state)


@router.get("/products", response_model=list[ProductOut], tags=["lookup"], responses=ERRORS)
def products(state: StateDep,
             brand: Annotated[str | None, Query(max_length=100)] = None,
             category: Annotated[str | None, Query(max_length=100)] = None,
             q: Annotated[str | None, Query(max_length=100, description="name substring")] = None,
             limit: Annotated[int, Query(ge=1, le=3000)] = 3000) -> list[ProductOut]:
    #Products, optionally filtered by brand, category and name substring
    scope = validate_filters(ScopeIn(brand=brand, category=category), state)
    needle = (q or "").strip().casefold()
    out = [p for p in state.catalog.products
           if (not scope.brand or p.brand == scope.brand)
           and (not scope.category or p.category == scope.category)
           and needle in p.product_name.casefold()]
    return out[:limit]


@router.get("/brands", response_model=list[BrandOut], tags=["lookup"])
def brands(state: StateDep) -> list[BrandOut]:
    #All brands (review counts on canonical reviews)
    return state.catalog.brands


@router.get("/categories", response_model=list[CategoryOut], tags=["lookup"])
def categories(state: StateDep) -> list[CategoryOut]:
    #All secondary categories (review counts on canonical reviews)
    return state.catalog.categories


@router.get("/factors", response_model=list[str], tags=["lookup"])
def factors(state: StateDep) -> list[str]:
    #Lexicon-v2 fector names usable in `filters.factors`
    return list(state.factor_names)

@router.post("/search", response_model=SearchOut, tags=["retrieval"], responses=ERRORS)
def search(req: SearchRequest, state: StateDep) -> SearchOut:
    #Semantic search over reviews (no LLM)
    f = validate_filters(req.filters, state)
    t0 = time.perf_counter()
    hits = state.retriever.search(req.query, k=req.k, filters=f.to_filters(), mmr=req.mmr)
    best = min((h.distance for h in hits), default=None)
    return SearchOut(query=req.query, n_hits=len(hits),
                     best_distance=None if best is None else round(best, 4),
                     hits=[ReviewOut.from_hit(h) for h in hits],
                     timing_ms=round(1000 * (time.perf_counter() - t0), 1))


@router.post("/profile", response_model=ProfileOut, tags=["retrieval"], responses=ERRORS)
def profile(req: ProfileRequest, state: StateDep) -> ProfileOut:
    #Complaint profile of a scope: factor statistics + typical reviews (cached, no LLM)
    scope = validate_filters(req, state)
    t0 = time.perf_counter()
    prof, cached = state.rag.profile_with_flag(scope.to_filters())
    return ProfileOut.from_profile(prof, scope, cached, 1000 * (time.perf_counter() - t0))


@router.get("/priority", response_model=PriorityOut, tags=["priority"],
            responses=PRIORITY_ERRORS)
def priority(state: StateDep,
             level: PriorityLevel = "global",
             name: Annotated[str | None, Query(max_length=100, description=
                             "product_id, brand or category (not used for global)")] = None,
             view: PriorityView = "score",
             limit: Annotated[int, Query(ge=1, le=20)] = 20) -> PriorityOut:
    #Factor priorities of one scope (precomputed heuristic score, no LLM)
    table = get_priority(state)
    scope_id = resolve_priority_scope(level, name, state)
    rows = table.scope(level, scope_id)
    first = rows.iloc[0] if len(rows) else None
    return PriorityOut(
        level=level, scope_id=scope_id, view=view,
        scope_name=None if first is None else first["scope_name"],
        n_neg=0 if first is None else int(first["n_neg"]),
        n_pos=0 if first is None else int(first["n_pos"]),
        factors=priority_records(apply_view(rows, view).head(limit)),
        outcome=priority_records(rows[rows["is_outcome"]]))


@router.get("/priority/top", response_model=PriorityTopOut, tags=["priority"],
            responses=PRIORITY_ERRORS)
def priority_top(state: StateDep,
                 level: PriorityLevel = "product",
                 factor: Annotated[str | None, Query(max_length=50)] = None,
                 brand: Annotated[str | None, Query(max_length=100)] = None,
                 category: Annotated[str | None, Query(max_length=100)] = None,
                 view: PriorityView = "score",
                 limit: Annotated[int, Query(ge=1, le=100)] = 20) -> PriorityTopOut:
    #Cross-scope ranking of (scope, factor) issues, e.g. products with reformulation complaints
    table = get_priority(state)
    filters = validate_top_filters(level, factor, brand, category, state)
    rows = table.top(level, view, **filters)
    return PriorityTopOut(level=level, view=view, filters=filters, n_total=len(rows),
                          items=priority_records(rows.head(limit)))


@router.post("/ask", response_model=AnswerOut, tags=["rag"], responses=LLM_ERRORS)
def ask(req: AskRequest, state: StateDep) -> AnswerOut:
    #RAG answer (blocking). Retrieval refusals return immediately without the LLM
    p = prepare_question(req, state)
    if p.insufficient:
        ans = state.rag.refusal(p)
    else:
        with llm_slot(state):
            ans = state.rag.complete(p)
    return AnswerOut.from_answer(ans, include_prompt=req.include_prompt)


@router.post("/ask/stream", tags=["rag"], responses=ERRORS,
             response_class=StreamingResponse)
def ask_stream(req: AskRequest, state: StateDep) -> StreamingResponse:
    #RAG answer as NDJSON events: meta, token*, then done (or error)
    p= prepare_question(req, state)

    def events() -> Iterator[bytes]:
        #Events stream; the LLM slot is held only while tokens are generated
        yield ndjson(MetaEvent.from_prepared(p))
        if p.insufficient:
            ans = state.rag.refusal(p)
            yield ndjson(DoneEvent(answer=AnswerOut.from_answer(ans, req.include_prompt)))
            return
        try:
            with llm_slot(state):
                for kind, obj in state.rag.stream_llm(p):
                    if kind == "token":
                        yield ndjson(TokenEvent(text=obj))
                    else:
                        yield ndjson(DoneEvent(
                            answer=AnswerOut.from_answer(obj, req.include_prompt)))
        except LLMBusy as exc:
            yield ndjson(ErrorEvent(status=503, detail=str(exc)))
        except OllamaError as exc:
            yield ndjson(ErrorEvent(status=ollama_status(exc), detail=ollama_detail(exc)))
        except Exception as exc:
            log.error("stream failed: %s", type(exc).__name__)
            yield ndjson(ErrorEvent(status=500, detail="internal error"))

    return StreamingResponse(events(), media_type="application/x-ndjson")


# --------------------------------------------------------------------------- app factory

def create_app(state_factory: Callable[[], AppState] = build_state) -> FastAPI:
    #Build the FastAPI app; `state_factory` is called once at startup

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        #Load the shared state once; nothing to release at shutdown
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        for noisy in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        app.state.bi = state_factory()
        start_prewarm(app.state.bi)
        yield

    app = FastAPI(title="Beauty Intelligence API", version=API_VERSION, lifespan=lifespan,
                  description="Cosmetic review insights: semantic search, complaint "
                              "profiles and grounded RAG answers (local LLM via Ollama)")
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        #Flatten FastAPI's error list into one ErrorOut message
        msgs = []
        for e in exc.errors():
            loc = ".".join(str(x) for x in e["loc"] if x not in ("body", "query")) or "body"
            msgs.append(f"{loc}: {e['msg']}")
        return error_response(422, "; ".join(msgs))

    @app.exception_handler(InputError)
    async def _input(request: Request, exc: InputError) -> JSONResponse:
        #Unknown sope / factor -> 422 with suggestions
        return error_response(422, exc.detail, exc.suggestions)

    @app.exception_handler(LLMBusy)
    async def _busy(request: Request, exc: LLMBusy) -> JSONResponse:
        #LLM slot not free within the queue timeout
        return error_response(503, str(exc))

    @app.exception_handler(PriorityUnavailable)
    async def _no_priority(request: Request, exc: PriorityUnavailable) -> JSONResponse:
        #priority_scores not computed -> 503
        return error_response(503, str(exc))

    @app.exception_handler(OllamaError)
    async def _ollama(request: Request, exc: OllamaError) -> JSONResponse:
        #Ollama unreachable (503), too slow (504) or other failure (502)
        return error_response(ollama_status(exc), ollama_detail(exc))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        #Anything else: generic 500, details only in the local console
        log.error("unhandled %s on %s %s", type(exc).__name__, request.method, request.url.path)
        return error_response(500, "internal error")

    @app.middleware("http")
    async def _log_requests(request: Request, call_next):
        #Log method, path, status and duration (until headers for streams)
        t0 = time.perf_counter()
        response = await call_next(request)
        log.info("%s %s -> %d (%.0f ms)", request.method, request.url.path,
                 response.status_code, 1000 * (time.perf_counter() - t0))
        return response

    return app


app = create_app()