"""HTTP client for the Beauty Intelligence API, used by the Streamlit app.

Pure Python (no Streamlit import), so it is unit-tested with httpx.MockTransport
and the app depends only on the API (no import from src/: the app can run in
its own container).

- Base URL from the BI_API_URL environment variable, default
  http://127.0.0.1:8000 (never localhost on Windows: IPv6 first, ~2 s per
  connection, see step 5).
- Every failure raises ApiError(status, detail, suggestions): status 0 means
  the API is unreachable or answered something invalid; otherwise it is the
  HTTP status with the API's ErrorOut body {detail, suggestions}.
- ask_stream yields the NDJSON events (meta, token*, done | error) as dicts.
  An `error` event is yielded, not raised, so the UI can keep the partial text;
  an HTTP error before the stream starts (e.g. 422) raises ApiError. Closing
  the generator early closes the connection (the API then frees the LLM slot).
- Empty values (None, "", []) are dropped from query params and bodies: the
  API forbids unknown fields and treats a missing field as "no filter".
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = httpx.Timeout(60.0, connect=3.0)
STREAM_TIMEOUT = httpx.Timeout(10.0, connect=3.0, read=300.0)
ASK_TIMEOUT = httpx.Timeout(10.0, connect=3.0, read=300.0)


class ApiError(Exception):
    """API failure: status 0 = unreachable / invalid response, else the HTTP status."""

    def __init__(self, status: int, detail: str, suggestions: list[str] | None = None):
        #Keep the status, a user-facing message and optional close valid names
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.suggestions = suggestions or []

    def __str__(self) -> str:
        #Message shown in the UI
        return self.detail if self.status == 0 else f"{self.status}: {self.detail}"


def clean(d: dict[str, Any] | None) -> dict[str, Any]:
    #Drop None, empty strings and empty lists (recursively for nested dicts)
    out: dict[str, Any] = {}
    for key, value in (d or {}).items():
        if isinstance(value, dict):
            value = clean(value)
        if value is None or value == "" or value == [] or value == {}:
            continue
        out[key] = value
    return out


class ApiClient:
    """Thin synchronous client over the API endpoints."""

    def __init__(self, base_url: str | None = None, transport: httpx.BaseTransport | None = None,
                 timeout: httpx.Timeout = DEFAULT_TIMEOUT):
        #Client on `base_url` (else BI_API_URL, else DEFAULT_URL)
        self.base_url = (base_url or os.environ.get("BI_API_URL") or DEFAULT_URL).rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        #Close the underlying connection pool
        self._client.close()

    def __enter__(self) -> "ApiClient":
        #Context manager support
        return self

    def __exit__(self, *exc) -> None:
        #Close on exit
        self.close()

    # ------------------------------------------------------------------ plumbing

    def _transport_error(self, exc: httpx.TransportError) -> ApiError:
        #ApiError(0, ...) for a network-level failure (no internals exposed)
        if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
            return ApiError(0, f"API unreachable at {self.base_url} (is uvicorn running?)")
        if isinstance(exc, httpx.TimeoutException):
            return ApiError(0, "the API did not answer in time")
        return ApiError(0, f"API connection error ({type(exc).__name__})")

    @staticmethod
    def _raise_for(resp: httpx.Response) -> None:
        #ApiError with the ErrorOut body if the response is not a success
        if resp.is_success:
            return
        try:
            body = resp.json()
            detail = str(body.get("detail", f"HTTP {resp.status_code}"))
            suggestions = list(body.get("suggestions", []))
        except (ValueError, AttributeError):
            detail, suggestions = f"HTTP {resp.status_code}", []
        raise ApiError(resp.status_code, detail, suggestions)

    def _request(self, method: str, path: str, *, params: dict | None = None,
                 body: dict | None = None, timeout: httpx.Timeout | None = None) -> Any:
        #Send a request and return the decoded JSON, or raise ApiError
        try:
            resp = self._client.request(
                method, path, params=clean(params), json=None if body is None else clean(body),
                timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT)
        except httpx.TransportError as exc:
            raise self._transport_error(exc) from exc
        self._raise_for(resp)
        try:
            return resp.json()
        except ValueError as exc:
            raise ApiError(0, "invalid JSON from the API") from exc

    # ------------------------------------------------------------------ lookups

    def health(self) -> dict:
        #GET /health (always 200; see `status`)
        return self._request("GET", "/health")

    def products(self, brand: str | None = None, category: str | None = None,
                 q: str | None = None) -> list[dict]:
        #GET /products, optionally filtered
        return self._request("GET", "/products",
                             params={"brand": brand, "category": category, "q": q})

    def brands(self) -> list[dict]:
        #GET /brands
        return self._request("GET", "/brands")

    def categories(self) -> list[dict]:
        #GET /categories
        return self._request("GET", "/categories")

    def factors(self) -> list[str]:
        #GET /factors
        return self._request("GET", "/factors")

    # ------------------------------------------------------------------ retrieval

    def search(self, query: str, filters: dict | None = None, k: int = 8,
               mmr: bool = False) -> dict:
        #POST /search (no LLM)
        return self._request("POST", "/search",
                             body={"query": query, "filters": filters, "k": k, "mmr": mmr})

    def profile(self, product_id: str | None = None, brand: str | None = None,
                category: str | None = None) -> dict:
        #POST /profile (a scope is required)
        return self._request("POST", "/profile", body={"product_id": product_id, "brand": brand,
                                                       "category": category})

    # ------------------------------------------------------------------ priority

    def priority(self, level: str = "global", name: str | None = None, view: str = "score",
                 limit: int = 20) -> dict:
        #GET /priority: factor priorities of one scope
        return self._request("GET", "/priority",
                             params={"level": level, "name": name, "view": view, "limit": limit})

    def priority_top(self, level: str = "product", factor: str | None = None,
                     brand: str | None = None, category: str | None = None,
                     view: str = "score", limit: int = 20) -> dict:
        #GET /priority/top: cross-scope ranking of issues
        return self._request("GET", "/priority/top",
                             params={"level": level, "factor": factor, "brand": brand,
                                     "category": category, "view": view, "limit": limit})

    # ------------------------------------------------------------------ RAG

    @staticmethod
    def _ask_body(question: str, filters: dict | None, mode: str, model: str | None,
                  k: int, mmr: bool) -> dict:
        #Request body shared by /ask and /ask/stream (model omitted -> API default)
        return {"question": question, "filters": filters, "mode": mode, "model": model,
                "k": k, "mmr": mmr}

    def ask(self, question: str, filters: dict | None = None, mode: str = "auto",
            model: str | None = None, k: int = 8, mmr: bool = False) -> dict:
        #POST /ask (blocking; the UI should prefer ask_stream)
        return self._request("POST", "/ask", body=self._ask_body(question, filters, mode,
                                                                 model, k, mmr),
                             timeout=ASK_TIMEOUT)

    def ask_stream(self, question: str, filters: dict | None = None, mode: str = "auto",
                   model: str | None = None, k: int = 8, mmr: bool = False) -> Iterator[dict]:
        #POST /ask/stream: yield the NDJSON events as dicts (meta, token*, done | error)
        body = clean(self._ask_body(question, filters, mode, model, k, mmr))
        try:
            with self._client.stream("POST", "/ask/stream", json=body,
                                     timeout=STREAM_TIMEOUT) as resp:
                if not resp.is_success:
                    resp.read()
                    self._raise_for(resp)
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except ValueError as exc:
                        raise ApiError(0, "invalid stream event from the API") from exc
        except httpx.TransportError as exc:
            raise self._transport_error(exc) from exc