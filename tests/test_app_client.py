"""Tests for the Streamlit API client (app/api_client.py) with httpx.MockTransport."""
import json

import httpx
import pytest

from app.api_client import ApiClient, ApiError, clean


def make_client(handler) -> ApiClient:
    #ApiClient whose requests go to `handler` instead of the network
    return ApiClient(base_url="http://test", transport=httpx.MockTransport(handler))


def test_clean_drops_empty_values():
    assert clean({"a": None, "b": "", "c": [], "d": {"x": None}, "e": 0, "f": "v"}) == \
        {"e": 0, "f": "v"}


def test_base_url_from_env(monkeypatch):
    monkeypatch.setenv("BI_API_URL", "http://127.0.0.1:9000/")
    with ApiClient() as c:
        assert c.base_url == "http://127.0.0.1:9000"


def test_get_drops_empty_params():
    seen = {}

    def handler(request):
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json=[])

    make_client(handler).products(brand="LANEIGE", category="", q=None)
    assert seen["params"] == {"brand": "LANEIGE"}


def test_ask_body_cleaned():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"text": "ok"})

    make_client(handler).ask("Does it smell?", filters={"brand": "X", "category": None,
                                                        "factors": []})
    assert seen["body"] == {"question": "Does it smell?", "filters": {"brand": "X"},
                            "mode": "auto", "k": 8, "mmr": False}


def test_error_body_parsed():
    def handler(request):
        return httpx.Response(422, json={"detail": "unknown brand 'Laneig'",
                                         "suggestions": ["LANEIGE"]})

    with pytest.raises(ApiError) as exc:
        make_client(handler).priority(level="brand", name="Laneig")
    assert exc.value.status == 422 and exc.value.suggestions == ["LANEIGE"]
    assert str(exc.value) == "422: unknown brand 'Laneig'"


def test_non_json_error():
    def handler(request):
        return httpx.Response(500, text="Internal Server Error")

    with pytest.raises(ApiError) as exc:
        make_client(handler).health()
    assert exc.value.status == 500 and exc.value.detail == "HTTP 500"


def test_connect_error_is_status_0():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError) as exc:
        make_client(handler).brands()
    assert exc.value.status == 0 and "unreachable at http://test" in exc.value.detail


def test_stream_yields_events_skipping_blank_lines():
    lines = [{"type": "meta", "mode": "search"}, {"type": "token", "text": "Hi"},
             {"type": "done", "answer": {"text": "Hi"}}]
    content = ("\n".join(json.dumps(x) for x in lines) + "\n\n").encode()

    def handler(request):
        return httpx.Response(200, content=content,
                              headers={"content-type": "application/x-ndjson"})

    events = list(make_client(handler).ask_stream("Does it smell?"))
    assert [e["type"] for e in events] == ["meta", "token", "done"]


def test_stream_error_event_is_yielded_not_raised():
    content = b'{"type": "meta"}\n{"type": "error", "status": 503, "detail": "busy"}\n'

    def handler(request):
        return httpx.Response(200, content=content)

    events = list(make_client(handler).ask_stream("Does it smell?"))
    assert events[-1] == {"type": "error", "status": 503, "detail": "busy"}


def test_stream_http_error_before_start():
    def handler(request):
        return httpx.Response(422, json={"detail": "question: too short", "suggestions": []})

    with pytest.raises(ApiError) as exc:
        list(make_client(handler).ask_stream("a"))
    assert exc.value.status == 422