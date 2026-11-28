"""API tests with a fake state (no Chroma, MiniLM, DuckDB) and a mocked LLM.

FakeRetriever returns fixed hits and a fixed profile and counts its calls;
FakeLLM replaces every Ollama call (autouse fixture), so no test can reach a
real server. TestClient is used as a context manager so the lifespan runs
with the injected state.
"""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.deps as deps
import src.rag.generate as generate
from api.deps import AppState, CachedRAG, Catalog, ProfileCache
from api.main import create_app
from api.schemas import ALLOWED_MODELS, BrandOut, CategoryOut, ProductOut
from src.rag.generate import QUALITY_MODEL, OllamaError, OllamaTimeout, OllamaUnavailable
from src.rag.retrieve import FactorEvidence, Hit, Profile

FACTORS = ["dryness", "scent", "skin_reaction", "value"]
WHITE_CAST = {"question": "Does it leave a white cast?", "model": "llama3.2:3b"}


# --------------------------------------------------------------------------- fakes

def make_hit(rid: str, distance: float, rating: int = 1, brand: str = "BrandX",
             product_id: str = "P1", **flags: bool) -> Hit:
    #Hit with the metadata keys the API and the prompt builders read
    polarity = "negative" if rating <= 2 else "neutral" if rating == 3 else "positive"
    md = {"product_id": product_id, "product_name": f"Product {product_id}", "brand": brand,
          "category": "Moisturizers", "rating": rating, "polarity": polarity, "year": 2021,
          "is_canonical": True}
    md.update({f"f_{f}": bool(flags.get(f, False)) for f in FACTORS})
    return Hit(rid, f"Review {rid}: leaves a white cast and smells odd.", distance, md)


class FakeRetriever:
    """Retriever stand-in: fixed hits / profile, records calls, optional failure"""

    factor_names = FACTORS

    def __init__(self):
        #Three relevant hits by default
        self.hits = [make_hit("r1", 0.2, scent=True), make_hit("r2", 0.3),
                     make_hit("r3", 0.4, rating=2)]
        self.search_calls: list = []
        self.profile_calls = 0
        self.fail: Exception | None = None
        self.col = SimpleNamespace(count=lambda: 1234)

    def search(self, query, k=10, filters=None, mmr=False, **kw):
        #Return the first k fixed hits (or raise `fail`)
        if self.fail:
            raise self.fail
        self.search_calls.append(filters)
        return self.hits[:k]

    def profile(self, filters, per_factor=3, **kw):
        #Fixed profile: one ranked factor + no_factor group
        self.profile_calls += 1
        h = self.hits
        return Profile(None, 10, 20, False, "excess",
                       [FactorEvidence("scent", 4, 0.4, [h[0], h[1]], 0.1)],
                       FactorEvidence("no_factor", 2, 0.2, [h[2]]))


class FakeLLM:
    """Replacement for ollama_chat / ollama_chat_stream with a settable reply or error"""

    def __init__(self):
        #Default reply cites one valid (R1) and one invalid (R9) review
        self.reply = "* Leaves a white cast [R1][R9]"
        self.error: Exception | None = None
        self.calls = 0

    def chat(self, model, system, user, *args, **kwargs) -> dict:
        #Non-streaming call
        self.calls += 1
        if self.error:
            raise self.error
        return {"message": {"content": self.reply}, "prompt_eval_count": 50,
                "eval_count": 10, "total_duration": 2e9}

    def stream(self, model, system, user, *args, **kwargs):
        #Streaming call: one chunk per word, then the final counters
        self.calls += 1
        if self.error:
            raise self.error
        words = self.reply.split(" ")
        for i, w in enumerate(words):
            yield {"message": {"content": w if i == 0 else " " + w}, "done": False}
        yield {"message": {"content": ""}, "done": True, "prompt_eval_count": 50,
               "eval_count": len(words), "total_duration": 2e9}


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(autouse=True)
def llm(monkeypatch) -> FakeLLM:
    #Mock every Ollama call for every test
    fake = FakeLLM()
    monkeypatch.setattr(generate, "ollama_chat", fake.chat)
    monkeypatch.setattr(generate, "ollama_chat_stream", fake.stream)
    monkeypatch.setattr(deps, "ollama_models", lambda *a, **k: list(ALLOWED_MODELS))
    return fake


@pytest.fixture
def fake() -> SimpleNamespace:
    #Fake state: tiny catalog + FakeRetriever + real CachedRAG / ProfileCache
    retriever = FakeRetriever()
    catalog = Catalog(
        products=[ProductOut(product_id="P1", product_name="Hydra Cream", brand="BrandX",
                             category="Moisturizers", n_reviews=100),
                  ProductOut(product_id="P2", product_name="Lip Mask", brand="LANEIGE",
                             category="Lip Balms & Treatments", n_reviews=50),
                  ProductOut(product_id="P3", product_name="Glow Balm", brand="LANEIGE",
                             category="Lip Balms & Treatments", n_reviews=30)],
        brands=[BrandOut(brand="BrandX", n_products=1, n_reviews=100),
                BrandOut(brand="LANEIGE", n_products=2, n_reviews=80)],
        categories=[CategoryOut(category="Moisturizers", n_products=1, n_reviews=100),
                    CategoryOut(category="Lip Balms & Treatments", n_products=2, n_reviews=80)])
    state = AppState(CachedRAG(retriever, QUALITY_MODEL, ProfileCache(4)), catalog,
                     llm_queue_timeout=0.1)
    return SimpleNamespace(state=state, retriever=retriever)


@pytest.fixture
def client(fake):
    #TestClient running the lifespan with the fake state
    with TestClient(create_app(lambda: fake.state)) as c:
        yield c


def ndjson_events(r) -> list[dict]:
    #Parse an NDJSON response body
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- health / lookup

def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["chroma_docs"] == 1234
    assert body["missing_models"] == []


def test_health_degraded_when_ollama_down(client, monkeypatch):
    def down(*a, **k):
        raise OllamaUnavailable("Ollama not reachable: refused")
    monkeypatch.setattr(deps, "ollama_models", down)
    body = client.get("/health").json()
    assert body["status"] == "degraded" and body["ollama_ok"] is False
    assert set(body["missing_models"]) == set(ALLOWED_MODELS)
    assert "ollama" in body["details"]


def test_products_case_insensitive_brand_and_substring(client):
    r = client.get("/products", params={"brand": "laneige", "q": "MASK"})
    assert r.status_code == 200
    assert [p["product_id"] for p in r.json()] == ["P2"]


def test_products_unknown_brand_suggestions(client):
    r = client.get("/products", params={"brand": "Laneig"})
    assert r.status_code == 422
    assert r.json() == {"detail": "unknown brand 'Laneig'", "suggestions": ["LANEIGE"]}


def test_lookup_lists(client):
    assert len(client.get("/brands").json()) == 2
    assert len(client.get("/categories").json()) == 2
    assert client.get("/factors").json() == FACTORS


# --------------------------------------------------------------------------- search / profile

def test_search_corrects_scope_before_retrieval(client, fake):
    r = client.post("/search", json={"query": "white cast", "filters": {"brand": "brandx"},
                                     "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["n_hits"] == 2 and body["best_distance"] == 0.2
    assert body["hits"][0]["factors"] == ["scent"]
    assert fake.retriever.search_calls[-1].brand == "BrandX"


def test_search_unknown_factor(client):
    r = client.post("/search", json={"query": "white cast", "filters": {"factors": ["scnet"]}})
    assert r.status_code == 422
    assert r.json()["suggestions"] == ["scent"]


def test_profile_requires_scope(client):
    r = client.post("/profile", json={})
    assert r.status_code == 422
    assert "scope is required" in r.json()["detail"]


def test_profile_cache_shared_with_ask(client, fake):
    r = client.post("/ask", json={"question": "What are the main complaints?",
                                  "filters": {"brand": "BrandX"}})
    assert r.status_code == 200 and r.json()["mode"] == "profile"
    stats = {s["factor"]: s for s in r.json()["stats"]}
    assert stats["scent"]["excess"] == pytest.approx(0.3)
    assert stats["no_factor"]["share_pos"] is None

    p = client.post("/profile", json={"brand": "BrandX"}).json()
    assert p["cached"] is True and p["n_docs"] == 10
    assert fake.retriever.profile_calls == 1


# --------------------------------------------------------------------------- ask

def test_ask_citations_and_hidden_prompt(client, llm):
    body = client.post("/ask", json=WHITE_CAST).json()
    assert body["refused"] is False and body["mode"] == "search"
    assert [c["label"] for c in body["citations"]] == ["R1"]
    assert body["citations"][0]["text"].startswith("Review r1")
    assert body["invalid_citations"] == ["R9"]
    assert len(body["context"]) == 3 and body["prompt"] is None
    assert llm.calls == 1


def test_ask_include_prompt(client):
    body = client.post("/ask", json={**WHITE_CAST, "include_prompt": True}).json()
    assert "Question: Does it leave a white cast?" in body["prompt"]


def test_ask_retrieval_refusal_skips_llm(client, fake, llm):
    fake.retriever.hits = [make_hit("far", 0.9)]
    body = client.post("/ask", json=WHITE_CAST).json()
    assert body["refused"] is True and body["refusal_source"] == "retrieval"
    assert body["best_distance"] == 0.9
    assert llm.calls == 0


def test_ask_profile_mode_without_scope(client):
    r = client.post("/ask", json={"question": "main complaints?", "mode": "profile"})
    assert r.status_code == 422
    assert "needs a scope" in r.json()["detail"]


def test_ask_validation_error_is_flattened(client):
    r = client.post("/ask", json={"question": "Does it smell?", "model": "qwen2.5:3b"})
    assert r.status_code == 422
    body = r.json()
    assert isinstance(body["detail"], str) and body["detail"].startswith("model:")


@pytest.mark.parametrize("exc, status", [(OllamaUnavailable("down"), 503),
                                         (OllamaTimeout("slow"), 504),
                                         (OllamaError("Ollama HTTP 404"), 502)])
def test_ask_ollama_errors(client, llm, exc, status):
    llm.error = exc
    r = client.post("/ask", json=WHITE_CAST)
    assert r.status_code == status
    assert set(r.json()) == {"detail", "suggestions"}
    assert ("is Ollama running" in r.json()["detail"]) == (status == 503)


def test_ask_llm_busy(client, fake):
    lock = fake.state.llm_lock
    assert lock.acquire(blocking=False)
    try:
        r = client.post("/ask", json=WHITE_CAST)
    finally:
        lock.release()
    assert r.status_code == 503 and "busy" in r.json()["detail"]


# --------------------------------------------------------------------------- stream

def test_stream_event_order_and_text(client, llm):
    r = client.post("/ask/stream", json=WHITE_CAST)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-ndjson")
    events = ndjson_events(r)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "meta" and kinds[-1] == "done"
    assert set(kinds[1:-1]) == {"token"}
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    answer = events[-1]["answer"]
    assert tokens == answer["text"] == llm.reply
    assert [c["label"] for c in answer["citations"]] == ["R1"]
    assert len(events[0]["context"]) == 3


def test_stream_retrieval_refusal(client, fake, llm):
    fake.retriever.hits = [make_hit("far", 0.9)]
    events = ndjson_events(client.post("/ask/stream", json=WHITE_CAST))
    assert [e["type"] for e in events] == ["meta", "done"]
    assert events[1]["answer"]["refusal_source"] == "retrieval"
    assert llm.calls == 0


def test_stream_ollama_down_error_event_releases_lock(client, fake, llm):
    llm.error = OllamaUnavailable("down")
    events = ndjson_events(client.post("/ask/stream", json=WHITE_CAST))
    assert [e["type"] for e in events] == ["meta", "error"]
    assert events[1]["status"] == 503
    assert fake.state.llm_lock.acquire(blocking=False)
    fake.state.llm_lock.release()


def test_stream_validation_error_before_stream(client):
    r = client.post("/ask/stream", json={"question": "a"})
    assert r.status_code == 422


# --------------------------------------------------------------------------- privacy

def test_unexpected_error_hides_internals(fake):
    fake.retriever.fail = RuntimeError(r"boom in C:\Users\someone\secret\file.py")
    with TestClient(create_app(lambda: fake.state), raise_server_exceptions=False) as c:
        r = c.post("/search", json={"query": "white cast"})
    assert r.status_code == 500
    assert r.json() == {"detail": "internal error", "suggestions": []}
    assert "Users" not in r.text