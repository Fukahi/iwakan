"""Gemini 直結の明示的なコンテキストキャッシュ (モックで確かめる。実際の API では未確認)。"""
from __future__ import annotations

import pytest

from iwakan.providers import _http
from iwakan.providers import gemini as g
from iwakan.providers.gemini import CONTEXT_CACHE_AFTER, GeminiProvider

MSG = [
    {"role": "system", "content": "指示と分類表"},
    {"role": "user", "content": "例の入力"},
    {"role": "assistant", "content": '{"findings": []}'},
]
OK = {"candidates": [{"content": {"parts": [{"text": '{"findings": []}'}]}, "finishReason": "STOP"}]}


def _run(monkeypatch, n, *, create=None, use_error=None):
    calls = []

    def post_json(url, body, headers=None, **kw):
        calls.append((url, body))
        if url.endswith("/cachedContents"):
            if create:
                raise create
            return {"name": "cachedContents/abc"}
        if use_error and "cachedContent" in body:
            raise use_error
        return OK

    monkeypatch.setattr(_http, "post_json", post_json)
    p = GeminiProvider("gemini-x", api_key="k")
    for i in range(n):
        p.complete(MSG + [{"role": "user", "content": f"本文{i}"}], {"type": "object"})
    return calls


def test_cache_is_created_on_the_nth_call_and_used_after(monkeypatch):
    calls = _run(monkeypatch, CONTEXT_CACHE_AFTER + 2)
    creates = [b for u, b in calls if u.endswith("/cachedContents")]
    assert len(creates) == 1
    assert creates[0]["systemInstruction"]["parts"][0]["text"] == "指示と分類表"
    assert len(creates[0]["contents"]) == 2 and creates[0]["model"] == "models/gemini-x"
    gens = [b for u, b in calls if u.endswith(":generateContent")]
    assert all("cachedContent" not in b for b in gens[: CONTEXT_CACHE_AFTER - 1])
    for b in gens[CONTEXT_CACHE_AFTER - 1:]:
        assert b["cachedContent"] == "cachedContents/abc" and "systemInstruction" not in b
        assert len(b["contents"]) == 1 and b["contents"][0]["parts"][0]["text"].startswith("本文")
        assert "responseSchema" in b["generationConfig"]


def test_create_failure_is_tried_once_and_falls_back(monkeypatch):
    calls = _run(monkeypatch, CONTEXT_CACHE_AFTER + 3, create=_http.HTTPError(400, "too small", "u"))
    assert sum(u.endswith("/cachedContents") for u, _ in calls) == 1
    assert all("cachedContent" not in b for u, b in calls if u.endswith(":generateContent"))


def test_use_failure_resends_full_body(monkeypatch):
    calls = _run(monkeypatch, CONTEXT_CACHE_AFTER + 1, use_error=_http.HTTPError(404, "not found", "u"))
    gens = [b for u, b in calls if u.endswith(":generateContent")]
    # 5回目: キャッシュ付きで失敗 → 全文で送り直し。6回目は全文
    assert "cachedContent" in gens[CONTEXT_CACHE_AFTER - 1]
    assert "systemInstruction" in gens[CONTEXT_CACHE_AFTER] and "systemInstruction" in gens[-1]
    assert sum(u.endswith("/cachedContents") for u, _ in calls) == 1


def test_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("IWAKAN_GEMINI_CONTEXT_CACHE", "0")
    calls = _run(monkeypatch, CONTEXT_CACHE_AFTER + 2)
    assert not any(u.endswith("/cachedContents") for u, _ in calls)


def test_expired_cache_is_recreated(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(g.time, "monotonic", lambda: clock["t"])
    calls = []

    def post_json(url, body, headers=None, **kw):
        calls.append(url)
        return {"name": f"cachedContents/{len(calls)}"} if url.endswith("/cachedContents") else OK

    monkeypatch.setattr(_http, "post_json", post_json)
    p = GeminiProvider("gemini-x", api_key="k")
    for i in range(CONTEXT_CACHE_AFTER):
        p.complete(MSG + [{"role": "user", "content": "本文"}], {"type": "object"})
    clock["t"] += g.CONTEXT_CACHE_TTL
    p.complete(MSG + [{"role": "user", "content": "本文"}], {"type": "object"})
    assert sum(u.endswith("/cachedContents") for u in calls) == 2
