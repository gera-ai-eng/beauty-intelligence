"""Benchmark local Ollama models on CPU for the RAG step.

Each model receives the same RAG-shaped prompts: system instructions, ten real
negative reviews of one product (numbered R1..R10) and a question asking for
the main complaints with citations. Every timed run uses a DIFFERENT product so
that Ollama's prompt-prefix cache cannot make prompt processing look faster
than it will be on real queries.

Timings come from Ollama's own response fields (nanoseconds), not from a wall
clock around the HTTP call, so prompt processing and generation are reported
separately. A warm-up call loads the model first; its load time is recorded
on its own.
"""

import argparse
import json
import os
import platform
import statistics
import urllib.error
import urllib.request
from pathlib import Path

import duckdb

from src.config import DB_PATH
from src.rag.generate import HOST

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "llm_latency.json"
DEFAULT_MODELS = ["qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b"]
N_REVIEWS = 10

SYSTEM_PROMPT = (
    "You are a product insights analyst. Answer ONLY from the customer reviews provided."
    "Cite every claim with the review ids in square brackets, e.g. [R2][R7]."
    "If the reviews do not contain enough information to answer, say so explicitly instead"
    "of guessing. Be concise: at most 5 bullet points."
)

def ollama(path, payload=None, timeout=900):
    """Call the Ollama HTTP API and return the decoded JSON response.
    A GET is sent when ``payload`` is None, otherwise a POST with a JSON body."""

    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{HOST}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def available_models():
    #Return the set of model names already pulled in the local ollama
    names = set()
    for m in ollama("/api/tags").get("models", []):
        names.add(m["name"])
        if m["name"].endswith(":latest"):
            names.add(m["name"].removesuffix(":latest"))
    return names


def load_contexts(n_products):
    """Build one RAG prompt per product from the products with most negatives.
    Returns a list of dicts {product_id, product_name, brand_name, question, context}.
    Reviews are ordered bu review_id so prompts are reproducible."""

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        products = con.execute(
            """
            SELECT product_id,
                   any_value(product_name) AS product_name,
                   any_value(brand_name)   AS brand_name,
                   count(*)                AS n_neg
            FROM reviews_clean
            WHERE is_negative AND text_len_words >= 5
            GROUP BY product_id
            ORDER BY n_neg DESC, product_id
            LIMIT ?
            """,
            [n_products],
        ).fetchall()

        contexts = []
        for product_id, product_name, brand_name, _ in products:
            rows = con.execute(
                """
                SELECT review_title, review_text, rating
                FROM reviews_clean
                WHERE product_id = ? AND is_negative AND text_len_words >= 5
                ORDER BY review_id
                LIMIT ?
                """,
                [product_id, N_REVIEWS],
            ).fetchall()
            lines = []
            for i, (title, text, rating) in enumerate(rows, start=1):
                head = f"{title}. " if title else ""
                lines.append(f"[R{i}] ({int(rating)} stars) {head}{text}")
            contexts.append(
                {
                    "product_id": product_id,
                    "product_name": product_name,
                    "brand_name": brand_name,
                    "question": (
                        f"What are the main complaints about '{product_name}' "
                        f"by {brand_name}? Cite the reviews you use."
                    ),
                    "context": "\n".join(lines),
                }
            )
        return contexts
    finally:
        con.close()


def chat(model, system, user, num_ctx):
    #Send one non-streaming chat request with deterministic options
    return ollama(
        "/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": 0, "seed": 42, "num_ctx": num_ctx},
        },
    )


def run_metrics(resp):
    #Convert Ollama's nanosecond timing fields into seconds and tokens/s
    ns = 1e9
    p_n = resp.get("prompt_eval_count", 0)
    p_s = resp.get("prompt_eval_duration", 0) / ns
    g_n = resp.get("eval_count", 0)
    g_s = resp.get("eval_duration", 0) / ns
    return {
        "prompt_tokens": p_n,
        "prompt_s": round(p_s, 2),
        "prompt_tok_per_s": round(p_n / p_s, 1) if p_s else None,
        "gen_tokens": g_n,
        "gen_s": round(g_s, 2),
        "gen_tok_per_s": round(g_n / g_s, 1) if g_s else None,
        "total_s": round(resp.get("total_duration", 0) / ns, 2),
    }


def bench_model(model, contexts, num_ctx):
    #Warm up then time one run per context; return per-run and summary stats
    ollama("/api/generate", {"model": model, "keep_alive": 0})
    warm = chat(model, "Reply with OK", "OK?", num_ctx)
    load_s = round(warm.get("load_duration", 0) / 1e9, 2)
    print(f"  loaded in {load_s} s")

    runs = []
    for i, ctx in enumerate(contexts, start=1):
        user = f"Reviews:\n{ctx['context']}\n\nQuestion: {ctx['question']}"
        resp = chat(model, SYSTEM_PROMPT, user, num_ctx)
        m = run_metrics(resp)
        m["product_id"] = ctx["product_id"]
        m["answer"] = resp["message"]["content"]
        runs.append(m)
        print(
            f"  run {i}: prompt {m['prompt_tokens']} tok @ {m['prompt_tok_per_s']} tok/s"
            f" | gen {m['gen_tokens']} tok @ {m['gen_tok_per_s']} tok/s"
            f" | total {m['total_s']} s"
        )

    def med(key):
        vals = [r[key] for r in runs if r[key] is not None]
        return round(statistics.median(vals), 2) if vals else None

    summary = {
        "load_s": load_s,
        "median_prompt_tokens": med("prompt_tokens"),
        "median_prompt_tok_per_s": med("prompt_tok_per_s"),
        "median_gen_tokens": med("gen_tokens"),
        "median_gen_tok_per_s": med("gen_tok_per_s"),
        "median_total_s": med("total_s"),
    }
    return {"summary": summary, "runs": runs}


def main():
    #Parse arguments, benchmark each available model, write the JSON report
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--num-ctx", type=int, default=4096)
    args = parser.parse_args()

    try:
        pulled = available_models()
    except urllib.error.URLError as exc:
        raise SystemExit(f"Ollama not reachable at {HOST} ({exc}). Is it running?")

    models = [m for m in args.models if m in pulled]
    for m in sorted(set(args.models) - set(models)):
        print(f"skip {m}: not pulled (run `ollama pull {m}`)")
    if not models:
        raise SystemExit("No requested model is available")

    contexts = load_contexts(args.runs)
    results = {}
    for model in models:
        print(f"\n=== {model} ===")
        results[model] = bench_model(model, contexts, args.num_ctx)

    report = {
        "machine": {"os": platform.system(), "cpu_count": os.cpu_count()},
        "settings": {
            "num_ctx": args.num_ctx,
            "runs": args.runs,
            "n_reviews_in_context": N_REVIEWS,
            "temperature": 0,
        },
        "products": [
            {k: c[k] for k in ("product_id", "product_name", "brand_name")}
            for c in contexts
        ],
        "models": results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== summary (medians) ===")
    for model, res in results.items():
        s = res["summary"]
        print(
            f"{model:<14} load {s['load_s']:>5} s | prompt {s['median_prompt_tok_per_s']} tok/s"
            f" | gen {s['median_gen_tok_per_s']} tok/s | total {s['median_total_s']} s"
        )
    print(f"\nreport -> {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()