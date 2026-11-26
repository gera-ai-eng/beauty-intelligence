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
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field

from src.rag.retrieve import Filters, Hit, Profile, Retriever

HOST = "http://localhost:11434"
QUALITY_MODEL = "qwen2.5:7b"
FAST_MODEL = "llama3.2:3b"
REFUSAL = "NOT ENOUGH EVIDENCE"
MAX_DISTANCE = 0.60
MAX_WORDS = 120
PROFILE_PER_FACTOR = 2
PROFILE_MAX_WORDS = 80
NUM_PREDICT = 350
NUM_CTX = 4096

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


@dataclass
class Citation:
    #A context review cited in the answer

    label: str
    review_id: str
    rating: int
    brand: str
    product_name: str


@dataclass
class Answer:
    #Generated answer with everything needed for evaluation and display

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

    def to_dict(self) -> dict:
        """JSON-serialisable view."""
        return asdict(self)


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
    """Human-readable scope for the profile prompt."""
    md = sample.metadata if sample else {}
    if filters.product_id:
        return (f"the product '{md.get('product_name', filters.product_id)}' "
                f"by {md.get('brand', 'unknown brand')}")
    if filters.brand:
        return f"the brand {filters.brand}"
    return f"the category {filters.category}"


def build_search_context(question: str, hits: list[Hit]) -> tuple[str, dict[str, Hit]]:
    """User message for search mode + label -> Hit mapping."""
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


def ollama_chat(model: str, system: str, user: str, host: str = HOST,
                timeout: int = 900) -> dict:
    #One deterministic, non-streaming chat call to the local Ollama server
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT},
    }
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama call failed ({host}, model {model}): {exc}") from exc


def parse_citations(text: str, labels: dict[str, Hit]) -> tuple[list[str], list[str]]:
    """Cited labels in order of first appearance, split into (valid, invalid)."""
    found: list[str] = []
    for group in CITE_GROUP_RE.findall(text):
        for num in CITE_ID_RE.findall(group):
            lab = f"R{num}"
            if lab not in found:
                found.append(lab)
    return [x for x in found if x in labels], [x for x in found if x not in labels]


class RAG:
    #Retriever + Ollama model; one `answer()` call per question

    def __init__(self, retriever: Retriever | None = None, model: str = QUALITY_MODEL):
        """Reuse an existing Retriever (encoder + collection) when given."""
        self.retriever = retriever or Retriever()
        self.model = model

    def answer(self, question: str, filters: Filters | None = None, mode: str = "auto",
               k: int = 8, mmr: bool = False, model: str | None = None,
               max_distance: float = MAX_DISTANCE) -> Answer:
        #Retrieve, build the prompt, call the LLM (unless refused upstream), parse citations
        filters = filters or Filters()
        model = model or self.model
        mode = choose_mode(question, filters, mode)
        t0 = time.perf_counter()

        if mode == "profile":
            prof = self.retriever.profile(filters, per_factor=PROFILE_PER_FACTOR)
            prompt, labels = build_profile_context(question, prof, filters)
            insufficient = prof.n_docs == 0
            stats = [{"factor": fe.factor, "n": fe.n, "share": round(fe.share, 4),
                      "share_pos": None if fe.share_pos is None else round(fe.share_pos, 4)}
                     for fe in [*prof.factors, prof.no_factor]]
        else:
            hits = self.retriever.search(question, k=k, filters=filters, mmr=mmr)
            prompt, labels = build_search_context(question, hits)
            insufficient = not hits or min(h.distance for h in hits) > max_distance
            stats = []
        t_retrieval = time.perf_counter() - t0
        context = {lab: h.review_id for lab, h in labels.items()}

        if insufficient:
            return Answer(question, mode, model,
                          f"{REFUSAL}: no sufficiently relevant review was retrieved.",
                          True, "retrieval", context, [], [],
                          {"retrieval_s": round(t_retrieval, 2), "llm_s": 0.0,
                           "total_s": round(time.perf_counter() - t0, 2)}, prompt, stats=stats)

        resp = ollama_chat(model, SYSTEM_PROMPT, prompt)
        text = resp["message"]["content"].strip()
        refused = text.upper().lstrip("*# ").startswith(REFUSAL)
        valid, invalid = parse_citations(text, labels)
        citations = [Citation(lab, labels[lab].review_id, int(labels[lab].metadata["rating"]),
                              labels[lab].metadata["brand"], labels[lab].metadata["product_name"])
                     for lab in valid]
        timings = {
            "retrieval_s": round(t_retrieval, 2),
            "prompt_tokens": resp.get("prompt_eval_count", 0),
            "gen_tokens": resp.get("eval_count", 0),
            "llm_s": round(resp.get("total_duration", 0) / 1e9, 2),
            "total_s": round(time.perf_counter() - t0, 2),
        }
        return Answer(question, mode, model, text, refused, "llm" if refused else None,
                      context, citations, invalid, timings, prompt, stats=stats)


def main() -> None:
    """CLI: answer one question and print answer, citations and timings."""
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
    args = ap.parse_args()

    filters = Filters(product_id=args.product_id, brand=args.brand, category=args.category,
                      polarity=tuple(args.polarity), factors=tuple(args.factors))
    ans = RAG(model=args.model).answer(args.question, filters=filters, mode=args.mode,
                                       k=args.k, mmr=args.mmr)

    if args.show_prompt:
        print("=" * 80 + "\n" + ans.prompt + "\n" + "=" * 80)
    print(f"mode: {ans.mode} | model: {ans.model} | refused: {ans.refused}"
          f"{f' ({ans.refusal_source})' if ans.refused else ''}\n")
    print(ans.text)
    print(f"\ncitations ({len(ans.citations)}/{len(ans.context)} context reviews cited):")
    for c in ans.citations:
        print(f"  {c.label:<4} {c.review_id} | {c.rating}* | {c.brand} | {c.product_name[:40]}")
    if ans.invalid_citations:
        print(f"  INVALID: {ans.invalid_citations}")
    print(f"\ntimings: {ans.timings}")


if __name__ == "__main__":
    main()