"""RAG answer generation: retrieval (search or profile) + local LLM via Ollama.

Two retrieval modes (see src.rag.retrieve):
- "search": semantic top-k reviews for specific questions ("does it leave a
  white cast?"). Refused WITHOUT calling the LLM when nothing is close enough
  (best cosine distance > MAX_DISTANCE, fixed a priori from observed distances,
  not tuned on the evaluation set);
- "profile": factor statistics + typical reviews for aggregate questions
  ("main complaints about X"); requires a scope filter.
"auto" picks profile when a scope is set and the question asks for an overview
(main / top / most common / biggest / overall / summarise...), search otherwise.

Context reviews are labelled R1..Rn (short ids are followed more reliably by
small models) and mapped back to review_ids. Every claim must cite [Rn];
citations that are not in the context are reported as invalid. When the
context is insufficient the model must start its answer with REFUSAL.

`RAG.answer()` returns a complete Answer; `RAG.stream()` yields the same
answer as events (meta, tokens, done). Both share `prepare()` (retrieval +
prompt) and `finalize()` (refusal detection + citation parsing).
"""
from __future__ import annotations
import os

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from src.rag.retrieve import Filters, Hit, Profile, Retriever

HOST = os.environ.get("BI_OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
"""Ollama base URL. Override with BI_OLLAMA_HOST (e.g. http://host.docker.internal:11434 in Docker)."""
QUALITY_MODEL = "qwen2.5:7b"
FAST_MODEL = "llama3.2:3b"
REFUSAL = "NOT ENOUGH EVIDENCE"
MAX_DISTANCE = 0.60
MAX_WORDS = 120
PROFILE_PER_FACTOR = 2
PROFILE_MAX_WORDS = 80
NUM_PREDICT = 350
NUM_CTX = 4096
STREAM_READ_TIMEOUT = 300

AGGREGATE_RE = re.compile(
    r"\b(main|top|most common|biggest|key|overall|general|summari[sz]e|summary|recurring)\b",
    re.IGNORECASE,
)
CITE_GROUP_RE = re.compile(r"\[([^\]]+)\]")
CITE_ID_RE = re.compile(r"R(\d+)")

SYSTEM_PROMPT = f"""You are a product insights analyst for a cosmetics retailer.
Rules:
1. Use ONLY the customer reviews provided in the context. Never use outside knowledge.
2. Cite every claim with the ids of the supporting reviews in square brackets, e.g. [R3] or [R2][R5]. Only cite ids that appear in the context.
3. A review can praise one aspect and criticise another: report an aspect as a complaint only if the review actually criticises it.
4. If the reviews do not contain enough information to answer the question, reply with "{REFUSAL}" followed by one sentence saying what is missing.
5. Be concise: at most 5 bullet points, most important first."""


class OllamaError(RuntimeError):
    """Ollama call failed (HTTP error, unknown model, error inside the stream)"""


class OllamaUnavailable(OllamaError):
    """Ollama server not reachable (not started, wrong host)"""


class OllamaTimeout(OllamaError):
    """Ollama did not answer within the timeout"""


@dataclass
class Citation:
    """A context review cited in the answer"""

    label: str
    review_id: str
    rating: int
    brand: str
    product_name: str


@dataclass
class Answer:
    """Generated answer with everything needed for evaluation and display.

    `best_distance` is the smallest cosine distance among retrieved reviews
    (search mode only, None in profile mode). `hits` maps context labels to
    the full retrieved reviews (texts for display); it is not serialised.
    """

    question: str
    mode: str
    model: str
    text: str
    refused: bool
    refusal_source: str | None
    context: dict[str, str]
    citations: list[Citation]
    invalid_citations: list[str]
    timings: dict
    prompt: str = field(repr=False, default="")
    stats: list[dict] = field(default_factory=list)
    best_distance: float | None = None
    hits: dict[str, Hit] = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self) -> dict:
        #JSON-serialisable view, without `hits` (same format as step-4 runs + best_distance)
        d = asdict(self)
        d.pop("hits")
        return d


@dataclass
class Prepared:
    """Retrieval result and prompt before the LLM call (shared by answer and stream)"""

    question: str
    mode: str
    model: str
    prompt: str
    labels: dict[str, Hit]
    stats: list[dict]
    insufficient: bool
    best_distance: float | None
    t0: float
    t_retrieval: float

    @property
    def context(self) -> dict[str, str]:
        #Label -> review_id mapping
        return {lab: h.review_id for lab, h in self.labels.items()}


def choose_mode(question: str, filters: Filters, mode: str = "auto") -> str:
    #Resolve "auto" to "profile" (scoped overview question) or "search"
    if mode != "auto":
        if mode not in ("search", "profile"):
            raise ValueError(f"unknown mode {mode!r}")
        return mode
    scoped = bool(filters.product_id or filters.brand or filters.category)
    return "profile" if scoped and AGGREGATE_RE.search(question) else "search"


def format_review(label: str, hit: Hit, max_words: int = MAX_WORDS) -> str:
    #One context line: label, rating, brand, product, year, truncated text
    md = hit.metadata
    words = hit.text.split()
    text = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
    return (f"[{label}] ({md['rating']} stars, {md['brand']} - {md['product_name']}, "
            f"{md['year']}) {text}")


def scope_label(filters: Filters, sample: Hit | None) -> str:
    #Human-readable scope for the profile prompt
    md = sample.metadata if sample else {}
    if filters.product_id:
        return (f"the product '{md.get('product_name', filters.product_id)}' "
                f"by {md.get('brand', 'unknown brand')}")
    if filters.brand:
        return f"the brand {filters.brand}"
    return f"the category {filters.category}"


def build_search_context(question: str, hits: list[Hit]) -> tuple[str, dict[str, Hit]]:
    #User message for search mode + label -> Hit mapping
    labels = {f"R{i}": h for i, h in enumerate(hits, start=1)}
    body = "\n".join(format_review(lab, h) for lab, h in labels.items())
    msg = (f"Context: {len(hits)} customer reviews retrieved for the question, "
           f"most relevant first.\n\n{body}\n\nQuestion: {question}")
    return msg, labels


def build_profile_context(question: str, prof: Profile,
                          filters: Filters) -> tuple[str, dict[str, Hit]]:
    #User message for profile mode (statistics + typical reviews) + label mapping
    labels: dict[str, Hit] = {}
    stats, sections = [], []
    for fe in [*prof.factors, prof.no_factor]:
        name = "no identified factor" if fe.factor == "no_factor" else fe.factor
        pos = "" if fe.share_pos is None else f" (vs {fe.share_pos:.1%} of positive reviews)"
        stats.append(f"- {name}: {fe.share:.1%} of negative reviews{pos}")
        lines = []
        for h in fe.examples:
            lab = f"R{len(labels) + 1}"
            labels[lab] = h
            lines.append(format_review(lab, h, max_words=PROFILE_MAX_WORDS))
        if lines:
            sections.append(f"### {name}\n" + "\n".join(lines))

    scope = scope_label(filters, next(iter(labels.values()), None))
    msg = (f"Context: complaint profile of {scope}, computed over {prof.n_docs:,} negative "
           f"reviews (1-2 stars) and {prof.n_pos:,} positive reviews.\n"
           "Factor statistics (labels come from a keyword lexicon: a review can mention a "
           "factor without complaining about it, so check the review text):\n"
           + "\n".join(stats)
           + "\n\nTypical negative reviews per factor:\n\n" + "\n\n".join(sections)
           + f"\n\nQuestion: {question}\n"
           "Instructions: summarise the main complaints in plain words, as reviewers express "
           "them; factor labels are approximate and can be misleading. Read every review, "
           "including those under 'no identified factor'. End every bullet with the ids of "
           "the reviews that support it, in square brackets, e.g. [R3][R7]. Do not quote "
           "percentages: the statistics are displayed to the user separately.")
    return msg, labels


def profile_stats(prof: Profile) -> list[dict]:
    #Factor statistics computed by code (displayed next to the LLM prose)
    return [{"factor": fe.factor, "n": fe.n, "share": round(fe.share, 4),
             "share_pos": None if fe.share_pos is None else round(fe.share_pos, 4)}
            for fe in [*prof.factors, prof.no_factor]]


def _chat_payload(model: str, system: str, user: str, stream: bool) -> dict:
    #Deterministic chat request body (same options for streaming and non-streaming)
    return {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": stream,
        "keep_alive": "10m",
        "options": {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT},
    }


def _open(url: str, payload: dict | None, timeout: float):
    """Open an HTTP request to Ollama (GET if no payload), mapping failures to OllamaError.

    urllib wraps CONNECTION failures in URLError, including connect timeouts (on
    Windows a closed local port times out instead of refusing): server unreachable
    -> OllamaUnavailable. A bare TimeoutError is raised while WAITING for the
    response of a connected server (slow generation) -> OllamaTimeout.
    """
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        raise OllamaError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise OllamaUnavailable(f"Ollama not reachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise OllamaTimeout(f"Ollama did not answer within {timeout} s") from exc


def ollama_models(host: str = HOST, timeout: float = 2.0) -> list[str]:
    #Names of the models installed on the Ollama server (raises OllamaError if unreachable)
    with _open(f"{host}/api/tags", None, timeout) as resp:
        return sorted(m["name"] for m in json.loads(resp.read()).get("models", []))


def ollama_chat(model: str, system: str, user: str, host: str = HOST,
                timeout: int = 900) -> dict:
    #One deterministic, non-streaming chat call to the local Ollama server
    with _open(f"{host}/api/chat", _chat_payload(model, system, user, False), timeout) as resp:
        try:
            return json.loads(resp.read())
        except TimeoutError as exc:
            raise OllamaTimeout(f"Ollama did not answer within {timeout} s") from exc


def ollama_chat_stream(model: str, system: str, user: str, host: str = HOST,
                       timeout: int = STREAM_READ_TIMEOUT) -> Iterator[dict]:
    """Streaming chat call: yields Ollama's JSON chunks; the last one has done=True + counts.

    `timeout` applies to each read (time without any new chunk), not to the whole answer.
    The request is only sent when the generator is first iterated.
    """
    with _open(f"{host}/api/chat", _chat_payload(model, system, user, True), timeout) as resp:
        try:
            for line in resp:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise OllamaError(f"Ollama error: {chunk['error']}")
                yield chunk
        except TimeoutError as exc:
            raise OllamaTimeout(f"no token from Ollama within {timeout} s") from exc


def parse_citations(text: str, labels: dict[str, Hit]) -> tuple[list[str], list[str]]:
    #Cited labels in order of first appearance, split into (valid, invalid)
    found: list[str] = []
    for group in CITE_GROUP_RE.findall(text):
        for num in CITE_ID_RE.findall(group):
            lab = f"R{num}"
            if lab not in found:
                found.append(lab)
    return [x for x in found if x in labels], [x for x in found if x not in labels]


def _citation(label: str, hit: Hit) -> Citation:
    #Citation record for one cited context review
    md = hit.metadata
    return Citation(label, hit.review_id, int(md["rating"]), md["brand"], md["product_name"])


class RAG:
    """Retriever + Ollama model; `answer()` or `stream()` per question"""

    def __init__(self, retriever: Retriever | None = None, model: str = QUALITY_MODEL):
        #Reuse an existing Retriever (encoder + collection) when given
        self.retriever = retriever or Retriever()
        self.model = model

    def get_profile(self, filters: Filters) -> Profile:
        #Complaint profile for a scope (overridden by the API to add a cache)
        return self.retriever.profile(filters, per_factor=PROFILE_PER_FACTOR)

    def prepare(self, question: str, filters: Filters | None = None, mode: str = "auto",
                k: int = 8, mmr: bool = False, model: str | None = None,
                max_distance: float = MAX_DISTANCE) -> Prepared:
        #Choose the mode, retrieve, build the prompt and decide the retrieval refusal
        filters = filters or Filters()
        model = model or self.model
        mode = choose_mode(question, filters, mode)
        t0 = time.perf_counter()

        if mode == "profile":
            prof = self.get_profile(filters)
            prompt, labels = build_profile_context(question, prof, filters)
            insufficient = prof.n_docs == 0
            stats = profile_stats(prof)
            best = None
        else:
            hits = self.retriever.search(question, k=k, filters=filters, mmr=mmr)
            prompt, labels = build_search_context(question, hits)
            best = min((h.distance for h in hits), default=None)
            insufficient = best is None or best > max_distance
            stats = []
        return Prepared(question, mode, model, prompt, labels, stats, insufficient,
                        None if best is None else round(best, 4),
                        t0, time.perf_counter() - t0)

    def refusal(self, p: Prepared) -> Answer:
        #Retrieval-level refusal (no LLM call)
        return Answer(
            question=p.question, mode=p.mode, model=p.model,
            text=f"{REFUSAL}: no sufficiently relevant review was retrieved.",
            refused=True, refusal_source="retrieval", context=p.context,
            citations=[], invalid_citations=[],
            timings={"retrieval_s": round(p.t_retrieval, 2), "llm_s": 0.0,
                     "total_s": round(time.perf_counter() - p.t0, 2)},
            prompt=p.prompt, stats=p.stats, best_distance=p.best_distance, hits=p.labels)

    def finalize(self, p: Prepared, text: str, resp: dict) -> Answer:
        #Build the Answer from the LLM text and Ollama's final counters
        text = text.strip()
        refused = text.upper().lstrip("*# ").startswith(REFUSAL)
        valid, invalid = parse_citations(text, p.labels)
        timings = {
            "retrieval_s": round(p.t_retrieval, 2),
            "prompt_tokens": resp.get("prompt_eval_count", 0),
            "gen_tokens": resp.get("eval_count", 0),
            "llm_s": round(resp.get("total_duration", 0) / 1e9, 2),
            "total_s": round(time.perf_counter() - p.t0, 2),
        }
        return Answer(
            question=p.question, mode=p.mode, model=p.model, text=text,
            refused=refused, refusal_source="llm" if refused else None,
            context=p.context, citations=[_citation(lab, p.labels[lab]) for lab in valid],
            invalid_citations=invalid, timings=timings, prompt=p.prompt,
            stats=p.stats, best_distance=p.best_distance, hits=p.labels)

    def complete(self, p: Prepared) -> Answer:
        #Non-streaming LLM call + parsing for a prepared question
        resp = ollama_chat(p.model, SYSTEM_PROMPT, p.prompt)
        return self.finalize(p, resp["message"]["content"], resp)

    def stream_llm(self, p: Prepared) -> Iterator[tuple[str, object]]:
        #Streaming LLM call for a prepared question: ("token", str)* then ("done", Answer)
        parts: list[str] = []
        final: dict = {}
        for chunk in ollama_chat_stream(p.model, SYSTEM_PROMPT, p.prompt):
            piece = chunk.get("message", {}).get("content", "")
            if piece:
                parts.append(piece)
                yield "token", piece
            if chunk.get("done"):
                final = chunk
        yield "done", self.finalize(p, "".join(parts), final)

    def answer(self, question: str, filters: Filters | None = None, mode: str = "auto",
               k: int = 8, mmr: bool = False, model: str | None = None,
               max_distance: float = MAX_DISTANCE) -> Answer:
        #Retrieve, build the prompt, call the LLM (unless refused upstream), parse citations
        p = self.prepare(question, filters, mode, k, mmr, model, max_distance)
        return self.refusal(p) if p.insufficient else self.complete(p)

    def stream(self, question: str, filters: Filters | None = None, mode: str = "auto",
               k: int = 8, mmr: bool = False, model: str | None = None,
               max_distance: float = MAX_DISTANCE) -> Iterator[tuple[str, object]]:
        """Event generator: ("meta", Prepared), ("token", str) per chunk, ("done", Answer).

        A retrieval refusal yields meta then done, without calling the LLM"""
        p = self.prepare(question, filters, mode, k, mmr, model, max_distance)
        yield "meta", p
        if p.insufficient:
            yield "done", self.refusal(p)
            return
        yield from self.stream_llm(p)


def main() -> None:
    #CLI: answer one question and print answer, citations and timings
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question")
    ap.add_argument("--mode", default="auto", choices=["auto", "search", "profile"])
    ap.add_argument("--model", default=QUALITY_MODEL)
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--mmr", action="store_true")
    ap.add_argument("--product-id")
    ap.add_argument("--brand")
    ap.add_argument("--category")
    ap.add_argument("--polarity", nargs="+", default=())
    ap.add_argument("--factor", nargs="+", default=(), dest="factors")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--stream", action="store_true", help="print tokens as they are generated")
    args = ap.parse_args()

    filters = Filters(product_id=args.product_id, brand=args.brand, category=args.category,
                      polarity=tuple(args.polarity), factors=tuple(args.factors))
    rag = RAG(model=args.model)
    kwargs = dict(filters=filters, mode=args.mode, k=args.k, mmr=args.mmr)

    if args.stream:
        ans = None
        t_first = None
        t_start = time.perf_counter()
        for kind, obj in rag.stream(args.question, **kwargs):
            if kind == "meta":
                print(f"mode: {obj.mode} | model: {obj.model} | best distance: "
                      f"{obj.best_distance} | {len(obj.labels)} context reviews\n")
            elif kind == "token":
                if t_first is None:
                    t_first = time.perf_counter() - t_start
                print(obj, end="", flush=True)
            else:
                ans = obj
        print()
        if ans.refusal_source == "retrieval":
            print(ans.text)
        if t_first is not None:
            print(f"\ntime to first token: {t_first:.1f} s")
    else:
        ans = rag.answer(args.question, **kwargs)
        print(f"mode: {ans.mode} | model: {ans.model} | best distance: {ans.best_distance}\n")
        print(ans.text)

    if args.show_prompt:
        print("=" * 80 + "\n" + ans.prompt + "\n" + "=" * 80)
    print(f"\nrefused: {ans.refused}{f' ({ans.refusal_source})' if ans.refused else ''}")
    print(f"citations ({len(ans.citations)}/{len(ans.context)} context reviews cited):")
    for c in ans.citations:
        print(f"  {c.label:<4} {c.review_id} | {c.rating}* | {c.brand} | {c.product_name[:40]}")
    if ans.invalid_citations:
        print(f"  INVALID: {ans.invalid_citations}")
    print(f"\ntimings: {ans.timings}")


if __name__ == "__main__":
    main()