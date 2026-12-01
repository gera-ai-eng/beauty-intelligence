"""Pydantic request / response schemas of the Beauty Intelligence API.

Requests forbid unknown fields (a typo returns 422 instead of being silently
ignored) and strip whitespace. Only the SHAPE of inputs is validated here;
whether a product / brand / category / factor exists is checked against the
data in api.deps (with suggestions).

Responses are built from the RAG objects (Hit, Profile, Answer, Prepared) by
`from_*` class methods. They never contain the prompt unless asked
(`include_prompt`) and never contain local paths. Figures (factor shares) come
from code, prose from the LLM.

Streaming (/ask/stream) returns NDJSON, one JSON object per line:
MetaEvent, then TokenEvent*, then DoneEvent; or ErrorEvent if something fails
after the response has started (the HTTP status is already 200 by then, so the
event carries the status code that would have been returned)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.rag.generate import FAST_MODEL, QUALITY_MODEL, Answer, Prepared
from src.rag.retrieve import FactorEvidence, Filters, Hit, Profile

ALLOWED_MODELS = (QUALITY_MODEL, FAST_MODEL)
Mode = Literal["auto", "search", "profile"]
Polarity = Literal["negative", "neutral", "positive"]
PriorityLevel = Literal["global", "category", "brand", "product"]
PriorityView = Literal["score", "specific"]


# --------------------------------------------------------------------------- requests

class _Request(BaseModel):
    """Base dor request bodies: unknown fields rejected, strings stripped"""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ScopeIn(_Request):
    """Product / brand / category scope; exact names as returned by the lookup endpoints"""

    product_id: str | None = Field(None, max_length=20, examples=["P420652"])
    brand: str | None = Field(None, max_length=100, examples=["Drunk Elephant"])
    category: str | None = Field(None, max_length=100, examples=["Moisturizers"])

    @field_validator("product_id", "brand", "category")
    @classmethod
    def _empty_to_none(cls, v: str | None) -> str | None:
        #Treat "" (e.g. an empty UI dropdown) as no filter
        return v or None

    @property
    def is_scoped(self) -> bool:
        #True if at least one of product_id / brand / category is set
        return bool(self.product_id or self.brand or self.category)

    def to_filters(self) -> Filters:
        #Retrieval filters for this scope (dedup is applied by the Retriever)
        return Filters(product_id=self.product_id, brand=self.brand, category=self.category)


class FiltersIn(ScopeIn):
    """Scope + optional metadata filters (all combined with AND)"""

    polarity: list[Polarity] = Field(default_factory=list)
    min_rating: int | None = Field(None, ge=1, le=5)
    max_rating: int | None = Field(None, ge=1, le=5)
    factors: list[str] = Field(default_factory=list, max_length=5,
                               description="lexicon-v2 factors, ALL required; see /factors")
    year_from: int | None = Field(None, ge=2000, le=2100)
    year_to: int | None = Field(None, ge=2000, le=2100)

    @model_validator(mode="after")
    def _check_ranges(self) -> "FiltersIn":
        #Reject inverted rating / year ranges
        if self.min_rating and self.max_rating and self.min_rating > self.max_rating:
            raise ValueError("min_rating must be <= max_rating")
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("year_from must be <= year_to")
        return self

    def to_filters(self) -> Filters:
        #Retrieval filters (canonical_only is decided by default_dedup)
        return Filters(product_id=self.product_id, brand=self.brand, category=self.category,
                       polarity=tuple(self.polarity), min_rating=self.min_rating,
                       max_rating=self.max_rating, factors=tuple(self.factors),
                       year_from=self.year_from, year_to=self.year_to)


class ProfileRequest(ScopeIn):
    """Complaint profile request: a scope is required"""

    @model_validator(mode="after")
    def _require_scope(self) -> "ProfileRequest":
        #A profile is only defined within a product, brand or category
        if not self.is_scoped:
            raise ValueError("a scope is required: product_id, brand or category")
        return self


class SearchRequest(_Request):
    """Semantic search, retrieval only (no LLM)"""

    query: str = Field(..., min_length=3, max_length=500)
    filters: FiltersIn = Field(default_factory=FiltersIn)
    k: int = Field(8, ge=1, le=20)
    mmr: bool = False


class AskRequest(_Request):
    """Question answered by the RAG pipeline (retrieval + LLM)"""

    question: str = Field(..., min_length=3, max_length=500,
                          examples=["Does it leave a white cast?"])
    filters: FiltersIn = Field(default_factory=FiltersIn)
    mode: Mode = "auto"
    model: str = Field(QUALITY_MODEL, description=f"one of {ALLOWED_MODELS}")
    k: int = Field(8, ge=1, le=20)
    mmr: bool = False
    include_prompt: bool = False

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str) -> str:
        #Only the two evaluated models are exposed
        if v not in ALLOWED_MODELS:
            raise ValueError(f"model must be one of {ALLOWED_MODELS}")
        return v


# --------------------------------------------------------------------------- responses

class ReviewOut(BaseModel):
    """One review as shown to the user (search hit, context review or profile example)"""

    label: str | None = Field(None, description="R1..Rn when the review was in the LLM context")
    review_id: str
    text: str
    rating: int
    polarity: str
    product_id: str
    product_name: str
    brand: str
    category: str
    year: int | None
    distance: float = Field(..., description="cosine distance to the query (search) "
                                             "or to the factor centroid (profile examples)")
    factors: list[str]

    @classmethod
    def from_hit(cls, hit: Hit, label: str | None = None) -> "ReviewOut":
        #Build from a retrieval Hit and its Chroma metadata
        md = hit.metadata
        return cls(label=label, review_id=hit.review_id, text=hit.text,
                   rating=int(md.get("rating", 0)), polarity=md.get("polarity", ""),
                   product_id=md.get("product_id", ""), product_name=md.get("product_name", ""),
                   brand=md.get("brand", ""), category=md.get("category", ""),
                   year=md.get("year"), distance=round(hit.distance, 4), factors=hit.factors)


class CitationOut(BaseModel):
    """A context review cited in the answer, with its text"""

    label: str
    review_id: str
    rating: int
    brand: str
    product_name: str
    text: str


class FactorStatOut(BaseModel):
    """Factor frequency within a scope (computed by code, not by the LLM)"""

    factor: str
    n: int
    share: float = Field(..., description="share of in-scope negative reviews flagging the factor")
    share_pos: float | None = Field(None, description="same share among in-scope positives")
    excess: float | None = Field(None, description="share - share_pos")

    @classmethod
    def from_stat(cls, s: dict) -> "FactorStatOut":
        #Build from an Answer.stats / Prepared.stats entry
        pos = s.get("share_pos")
        return cls(factor=s["factor"], n=s["n"], share=s["share"], share_pos=pos,
                   excess=None if pos is None else round(s["share"] - pos, 4))


class FactorProfileOut(FactorStatOut):
    """Factor statistics + its most typical negative reviews"""

    examples: list[ReviewOut]

    @classmethod
    def from_evidence(cls, fe: FactorEvidence) -> "FactorProfileOut":
        #Build from a Retriever FactorEvidence
        return cls(factor=fe.factor, n=fe.n, share=round(fe.share, 4),
                   share_pos=None if fe.share_pos is None else round(fe.share_pos, 4),
                   excess=None if fe.excess is None else round(fe.excess, 4),
                   examples=[ReviewOut.from_hit(h) for h in fe.examples])


class AnswerOut(BaseModel):
    """RAG answer: LLM prose + citations + full context + code-computed statistics"""

    question: str
    mode: Literal["search", "profile"]
    model: str
    text: str
    refused: bool
    refusal_source: Literal["retrieval", "llm"] | None
    best_distance: float | None = Field(None, description="search mode only")
    citations: list[CitationOut]
    invalid_citations: list[str]
    context: list[ReviewOut]
    stats: list[FactorStatOut]
    timings: dict[str, float | int]
    prompt: str | None = None

    @classmethod
    def from_answer(cls, ans: Answer, include_prompt: bool = False) -> "AnswerOut":
        #Build from a RAG Answer (texts taken from Answer.hits)
        texts = {lab: h.text for lab, h in ans.hits.items()}
        return cls(
            question=ans.question, mode=ans.mode, model=ans.model, text=ans.text,
            refused=ans.refused, refusal_source=ans.refusal_source,
            best_distance=ans.best_distance,
            citations=[CitationOut(**vars(c), text=texts.get(c.label, "")) for c in ans.citations],
            invalid_citations=ans.invalid_citations,
            context=[ReviewOut.from_hit(h, lab) for lab, h in ans.hits.items()],
            stats=[FactorStatOut.from_stat(s) for s in ans.stats],
            timings=ans.timings, prompt=ans.prompt if include_prompt else None)


class SearchOut(BaseModel):
    """Semantic search result (no LLM)"""

    query: str
    n_hits: int
    best_distance: float | None
    hits: list[ReviewOut]
    timing_ms: float


class ProfileOut(BaseModel):
    """Complaint profile of a scope: factor statistics + typical reviews (no LLM)"""

    scope: dict[str, str]
    n_docs: int = Field(..., description="in-scope negative reviews (canonical if no product)")
    n_pos: int
    ranking: Literal["excess", "share"]
    truncated: bool
    factors: list[FactorProfileOut]
    no_factor: FactorProfileOut
    cached: bool
    timing_ms: float

    @classmethod
    def from_profile(cls, prof: Profile, scope: ScopeIn, cached: bool,
                     timing_ms: float) -> "ProfileOut":
        #Buils from a Retriever Profile
        return cls(scope=scope.model_dump(exclude_none=True), n_docs=prof.n_docs,
                   n_pos=prof.n_pos, ranking=prof.ranking, truncated=prof.truncated,
                   factors=[FactorProfileOut.from_evidence(fe) for fe in prof.factors],
                   no_factor=FactorProfileOut.from_evidence(prof.no_factor),
                   cached=cached, timing_ms=round(timing_ms, 1))


class HealthOut(BaseModel):
    """Status of the three dependencies; "degraded" if any is down or a model is missing"""

    status: Literal["ok", "degraded"]
    chroma_ok: bool
    chroma_docs: int | None
    duckdb_ok: bool
    ollama_ok: bool
    ollama_models: list[str]
    missing_models: list[str]
    priority_ok: bool = False
    priority_rows: int | None = None
    prewarm: dict[str, int | bool] = Field(default_factory=dict)
    details: dict[str, str] = Field(default_factory=dict)


class ProductOut(BaseModel):
    """Product entry for UI dropdowns"""

    product_id: str
    product_name: str
    brand: str
    category: str | None
    n_reviews: int


class BrandOut(BaseModel):
    """Brand entry for UI dropdowns"""

    brand: str
    n_products: int
    n_reviews: int


class CategoryOut(BaseModel):
    """Category entry for UI dropdowns"""

    category: str
    n_products: int
    n_reviews: int


class FactorPriorityOut(BaseModel):
    """One (scope, factor) row of the priority table; every figure comes from code"""

    level: PriorityLevel
    scope_id: str
    scope_name: str | None
    brand: str | None
    category: str | None
    factor: str
    is_outcome: bool
    n_neg: int
    n_pos: int
    k_neg: int
    rate: float | None = Field(None, description="share of in-scope negatives flagging the factor")
    rate_lb: float | None = Field(None, description="Wilson 95% lower bound of rate")
    share_pos: float | None = Field(None, description="same share among in-scope positives "
                                                      "(0 if fewer than 10 positives)")
    excess_lb: float | None = Field(None, description="max(rate_lb - share_pos, 0)")
    severity: float | None = Field(None, description="P(1 star | neg, factor) / P(1 star | neg), "
                                                     "global per factor")
    impact: float | None = Field(None, description="mean rating drop when the factor is "
                                                   "mentioned (shrunk toward the global impact)")
    score: float | None = Field(None, description="excess_lb * ln(1 + k_neg) * severity * "
                                                  "max(impact, 0); null if unscored")
    rank: int | None = Field(None, description="rank of the score within the scope")
    rate_parent: float | None = Field(None, description="rate in the parent scope (global, "
                                                        "or the product's category)")
    over_index: float | None = Field(None, description="rate_lb / rate_parent")


class PriorityOut(BaseModel):
    """Factor priorities of one scope (heuristic score, see reports/priority_summary.json)"""

    level: PriorityLevel
    scope_id: str
    scope_name: str | None
    view: PriorityView
    n_neg: int
    n_pos: int
    factors: list[FactorPriorityOut] = Field(..., description="scored factors kept by the "
                                                              "view, best score first")
    outcome: list[FactorPriorityOut] = Field(..., description="outcome factors "
                                                              "(return_intent): stats, no score")


class PriorityTopOut(BaseModel):
    """Cross-scope ranking of (scope, factor) issues"""

    level: PriorityLevel
    view: PriorityView
    filters: dict[str, str]
    n_total: int = Field(..., description="matching rows before the limit")
    items: list[FactorPriorityOut]


class ErrorOut(BaseModel):
    """Error body; `suggestions` lists close valid names for an unknown scope"""

    detail: str
    suggestions: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- stream events
class MetaEvent(BaseModel):
    """First streamed event: mode, context reviews and statistics, before any token"""

    type: Literal["meta"] = "meta"
    mode: Literal["search", "profile"]
    model: str
    best_distance: float | None
    context: list[ReviewOut]
    stats: list[FactorStatOut]

    @classmethod
    def from_prepared(cls, p: Prepared) -> "MetaEvent":
        #Build from the RAG Prepared object (retrieval done, LLM not called yet)
        return cls(mode=p.mode, model=p.model, best_distance=p.best_distance,
                   context=[ReviewOut.from_hit(h, lab) for lab, h in p.labels.items()],
                   stats=[FactorStatOut.from_stat(s) for s in p.stats])


class TokenEvent(BaseModel):
    """A piece of generated text"""

    type: Literal["token"] = "token"
    text: str


class DoneEvent(BaseModel):
    """Last event: the complete answer (citations parsed, timings)"""

    type: Literal["done"] = "done"
    answer: AnswerOut


class ErrorEvent(BaseModel):
    """Failure after the stream has started (HTTP status already sent)"""

    type: Literal["error"] = "error"
    status: int
    detail: str