"""出力の上限、プロンプトキャッシュ、429 の待ち時間についてのテスト。"""
from __future__ import annotations

import email.utils
import io
import time
import urllib.error

import pytest

from iwakan.providers import _http
from iwakan.providers.anthropic import MAX_TOKENS_CAP as A_CAP, AnthropicProvider
from iwakan.providers.base import ProviderError
from iwakan.providers.gemini import GeminiProvider
from iwakan.providers.openai_compat import (
    DEFAULT_MAX_TOKENS,
    MAX_TOKENS_CAP,
    OpenAICompatProvider,
    is_thinking_model,
)

MSG = [
    {"role": "system", "content": "指示"},
    {"role": "user", "content": "例の入力"},
    {"role": "assistant", "content": '{"findings": []}'},
    {"role": "user", "content": "本文"},
]
SCHEMA = {"type": "object"}
GEMINI_COMPAT = "https://generativelanguage.googleapis.com/v1beta/openai/"


# ---------- OpenAI 互換経路: 思考モデルの初回の上限と思考レベル ----------

def test_thinking_models_start_with_large_limit(monkeypatch):
    monkeypatch.setenv("IWAKAN_API_KEY", "k")
    assert is_thinking_model("gemini-4-neon") and is_thinking_model("models/gemini-2.5-flash")
    assert is_thinking_model("o3-mini") and not is_thinking_model("llama-3.1-8b")
    assert OpenAICompatProvider("gemini-4-neon", base_url=GEMINI_COMPAT).max_tokens == MAX_TOKENS_CAP
    assert OpenAICompatProvider("llama-3.1-8b", base_url="http://x/v1").max_tokens == DEFAULT_MAX_TOKENS
    assert OpenAICompatProvider("gemini-4-neon", base_url=GEMINI_COMPAT, max_tokens=2048).max_tokens == 2048


def test_compat_sends_thinking_level_as_reasoning_effort(monkeypatch):
    monkeypatch.setenv("IWAKAN_API_KEY", "k")
    p = OpenAICompatProvider("gemini-4-neon-medium", base_url=GEMINI_COMPAT)
    assert p.model == "gemini-4-neon" and p.reasoning_effort == "medium"
    assert p.label.endswith(":gemini-4-neon-medium")
    assert p.params["reasoning_effort"] == "medium" and p.effective_params["thinking_level"] == "medium"
    sent = []

    def post(body):
        sent.append(body)
        return {"choices": [{"message": {"content": '{"findings": []}'}, "finish_reason": "stop"}]}

    monkeypatch.setattr(p, "_post", post)
    assert p.complete(MSG, SCHEMA) == {"findings": []}
    assert sent[0]["model"] == "gemini-4-neon" and sent[0]["reasoning_effort"] == "medium"
    assert "temperature" not in sent[0] and "seed" not in sent[0]  # Gemini 直結と同じ
    assert p.timeout == 300.0
    assert (sent[0].get("max_tokens") or sent[0].get("max_completion_tokens")) == MAX_TOKENS_CAP
    # 思考レベルのないモデル名では送らない
    q = OpenAICompatProvider("llama-3.1-8b", base_url="http://x/v1")
    from iwakan.providers.openai_compat import _VARIANTS

    plain = q._body(MSG, SCHEMA, "result", _VARIANTS[0])
    assert "reasoning_effort" not in plain and plain["temperature"] == 0 and q.timeout == 120.0


# ---------- Anthropic: キャッシュと上限 ----------

def test_anthropic_caches_system_and_last_example():
    p = AnthropicProvider("claude-x", api_key="k")
    body = p.build_body(MSG, SCHEMA, "result")
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    example, last = body["messages"][-2], body["messages"][-1]
    assert example["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert example["content"][0]["text"] == '{"findings": []}'
    assert last["content"] == "本文"  # 毎回変わる本文には付けない
    assert MSG[2]["content"] == '{"findings": []}'  # 渡したメッセージは変えない


def _tool(out: dict, stop: str = "tool_use") -> dict:
    return {"stop_reason": stop, "content": [{"type": "tool_use", "input": out}]}


def test_anthropic_raises_limit_when_output_is_cut(monkeypatch):
    p = AnthropicProvider("claude-x", api_key="k")
    sent = []

    def post(body):
        sent.append(body["max_tokens"])
        return _tool({}, "max_tokens") if body["max_tokens"] < 16384 else _tool({"findings": []})

    monkeypatch.setattr(p, "_post", post)
    assert p.complete(MSG, SCHEMA) == {"findings": []}
    assert sent == [4096, 16384]
    sent.clear()
    assert p.complete(MSG, SCHEMA) == {"findings": []} and sent == [16384]  # 上げた上限を使い続ける


def test_anthropic_cut_at_cap_is_an_error(monkeypatch):
    p = AnthropicProvider("claude-x", api_key="k")
    sent = []

    def post(body):
        sent.append(body["max_tokens"])
        return _tool({}, "max_tokens")

    monkeypatch.setattr(p, "_post", post)
    with pytest.raises(ProviderError, match="上限"):
        p.complete(MSG, SCHEMA)
    assert sent == [4096, 16384, A_CAP]


# ---------- Gemini 直結: 上限で切れたとき ----------

def test_gemini_direct_cut_by_limit_is_a_clear_error(monkeypatch):
    p = GeminiProvider("gemini-4-neon-medium", api_key="k")
    calls = []

    def post(body):
        calls.append(body)
        return {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"role": "model"}}]}

    monkeypatch.setattr(p, "_post", post)
    with pytest.raises(ProviderError, match="上限で切れました"):
        p.complete(MSG, SCHEMA)
    assert len(calls) == 1  # 同じ条件での送り直しはしない


def test_gemini_direct_complete_json_at_limit_is_used(monkeypatch):
    p = GeminiProvider("gemini-4-neon-medium", api_key="k")
    data = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"findings": []}'}]}}]}
    monkeypatch.setattr(p, "_post", lambda body: data)
    assert p.complete(MSG, SCHEMA) == {"findings": []}


# ---------- 429 の待ち時間 ----------

def _run_429(monkeypatch, headers: dict, body: str = "{}") -> list[float]:
    waits: list[float] = []
    calls = {"n": 0}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", headers, io.BytesIO(body.encode()))
        return Resp(b'{"ok": true}')

    clock = {"t": 1000.0}

    def sleep(s):
        waits.append(round(s, 3))
        clock["t"] += s

    monkeypatch.setattr(_http.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(_http.time, "sleep", sleep)
    monkeypatch.setattr(_http.time, "monotonic", lambda: clock["t"])
    assert _http.post_json("https://example.invalid/x", {}) == {"ok": True}
    return waits


def test_429_honours_retry_after_seconds(monkeypatch):
    assert _run_429(monkeypatch, {"Retry-After": "7"}) == [7.0]


def test_429_retry_after_is_capped(monkeypatch):
    assert _run_429(monkeypatch, {"Retry-After": "3600"}) == [_http.RETRY_AFTER_CAP]


def test_429_honours_retry_after_date(monkeypatch):
    when = email.utils.formatdate(time.time() + 20, usegmt=True)
    (w,) = _run_429(monkeypatch, {"Retry-After": when})
    assert 15 <= w <= 21


def test_429_honours_gemini_retry_delay_in_body(monkeypatch):
    body = '{"error": {"details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"}]}}'
    assert _run_429(monkeypatch, {}, body) == [12.0]


def test_429_without_hint_uses_backoff(monkeypatch):
    (w,) = _run_429(monkeypatch, {"Retry-After": "soon"})
    assert 2 <= w < 3


# ---------- iwakan rules: 例の選び方 ----------

def test_rules_examples_skip_quotes_contained_in_others():
    from iwakan.rules import build_rules

    def f(q, s, n=1):
        return [{"quote": q, "suggestion": s, "category": "R1", "severity": 2, "confidence": 0.9}] * n

    rows = [{"findings": f("確認することができます", "確認できます", 5) + f("ことができます", "できます", 4)
             + f("実行することができます", "実行できます", 3) + f("させていただきます", "します", 2)}]
    (rule,) = build_rules(rows, examples=3).rules
    bads = [e.bad for e in rule.examples]
    assert bads == ["確認することができます", "実行することができます", "させていただきます"]
    # 例が足りないときは、含まれる引用も使う
    (rule,) = build_rules(rows, examples=4).rules
    assert [e.bad for e in rule.examples][-1] == "ことができます"


def test_429_wait_is_shared_by_other_calls_to_the_same_host(monkeypatch):
    clock = {"t": 1000.0}
    waits: list[float] = []

    def sleep(s):
        waits.append(round(s, 3))
        clock["t"] += s

    monkeypatch.setattr(_http.time, "sleep", sleep)
    monkeypatch.setattr(_http.time, "monotonic", lambda: clock["t"])
    _http._hold_host("api.example.invalid", 9)  # 別のスレッドが 429 を受けた状態
    _http._wait_for_host("api.example.invalid")
    _http._wait_for_host("other.example.invalid")  # 別のホストは待たない
    assert waits == [9.0]
