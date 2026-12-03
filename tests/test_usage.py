"""トークン使用量 (usage) を meta に記録する。"""
from __future__ import annotations

from iwakan import Judge
from iwakan.cache import Cache
from iwakan.providers import _http
from iwakan.providers.anthropic import AnthropicProvider
from iwakan.providers.base import Provider, record_usage, start_usage, take_usage
from iwakan.providers.gemini import GeminiProvider
from iwakan.providers.openai_compat import OpenAICompatProvider

MSG = [{"role": "system", "content": "指示"}, {"role": "user", "content": "本文"}]
SCHEMA = {"type": "object"}
FINDINGS = '{"findings": []}'


def _usage_of(monkeypatch, provider, response):
    monkeypatch.setattr(_http, "post_json", lambda *a, **k: response)
    start_usage()
    provider.complete(MSG, SCHEMA)
    return take_usage()


def test_openai_usage_counts_reasoning_inside_completion(monkeypatch):
    monkeypatch.setenv("IWAKAN_API_KEY", "k")
    p = OpenAICompatProvider("gpt-x", base_url="http://x/v1")
    u = _usage_of(monkeypatch, p, {
        "choices": [{"message": {"content": FINDINGS}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 300, "total_tokens": 1300,
                  "prompt_tokens_details": {"cached_tokens": 800},
                  "completion_tokens_details": {"reasoning_tokens": 250}},
    })
    assert u == {"requests": 1, "input_tokens": 1000, "cached_input_tokens": 800,
                 "output_tokens": 300, "thinking_tokens": 250}


def test_compat_usage_with_thoughts_outside_completion(monkeypatch):
    # Gemini の OpenAI 互換経路は思考を completion_tokens に含めず、total との差に出る
    monkeypatch.setenv("IWAKAN_API_KEY", "k")
    p = OpenAICompatProvider("llama-x", base_url="http://x/v1")
    u = _usage_of(monkeypatch, p, {
        "choices": [{"message": {"content": FINDINGS}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1450},
    })
    assert (u["output_tokens"], u["thinking_tokens"]) == (450, 400)


def test_gemini_direct_usage(monkeypatch):
    p = GeminiProvider("gemini-x", api_key="k")
    u = _usage_of(monkeypatch, p, {
        "candidates": [{"content": {"parts": [{"text": FINDINGS}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 4000, "cachedContentTokenCount": 3500,
                          "candidatesTokenCount": 40, "thoughtsTokenCount": 900},
    })
    assert u == {"requests": 1, "input_tokens": 4000, "cached_input_tokens": 3500,
                 "output_tokens": 940, "thinking_tokens": 900}


def test_anthropic_usage_includes_cache_reads_in_input(monkeypatch):
    p = AnthropicProvider("claude-x", api_key="k")
    u = _usage_of(monkeypatch, p, {
        "content": [{"type": "tool_use", "name": "result", "input": {"findings": []}}],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 100, "cache_read_input_tokens": 3000,
                  "cache_creation_input_tokens": 0, "output_tokens": 60},
    })
    assert u == {"requests": 1, "input_tokens": 3100, "cached_input_tokens": 3000,
                 "output_tokens": 60, "thinking_tokens": 0}


def test_record_usage_does_nothing_unless_started():
    take_usage()
    record_usage(10, 0, 5, 0)  # 数え始めていない
    assert take_usage()["requests"] == 0


class _Counting(Provider):
    name = "counting"
    model = "counting-0"

    def __init__(self):
        self.n = 0

    def complete(self, messages, schema, *, schema_name="result"):
        self.n += 1
        record_usage(100, 20, 10, 5)
        return {"findings": []}


def test_check_sums_usage_and_counts_cache_hits(tmp_path):
    p = _Counting()
    j = Judge(provider=p, cache=Cache(tmp_path / "c.sqlite3"), max_chars=40)
    text = "これは一つ目の段落です。" * 3 + "\n\n" + "これは二つ目の段落です。" * 3
    r1 = j.check(text)
    n = r1.meta["chunks"]
    assert n >= 2
    assert r1.meta["usage"] == {"calls": n, "cached_calls": 0, "requests": n, "input_tokens": 100 * n,
                                "cached_input_tokens": 20 * n, "output_tokens": 10 * n, "thinking_tokens": 5 * n}
    r2 = j.check(text)
    assert r2.meta["usage"]["cached_calls"] == n and r2.meta["usage"]["requests"] == 0
    assert r2.meta["usage"]["input_tokens"] == 0


def test_panel_sums_usage(tmp_path):
    from iwakan.judge import Panel

    judges = [Judge(provider=_Counting(), cache=None) for _ in range(3)]
    r = Panel(judges).check("短い本文です。")
    assert r.meta["usage"]["calls"] == 3 and r.meta["usage"]["input_tokens"] == 300


def test_batch_groups_rows_by_context_and_keeps_output_order(tmp_path, monkeypatch):
    import json

    from iwakan import cli
    from iwakan.providers.mock import MockProvider

    seen = []
    orig = MockProvider.complete

    def complete(self, messages, schema, *, schema_name="result"):
        seen.append(next(t for t in "ABCD" if f"本文{t}" in messages[-1]["content"]))
        return orig(self, messages, schema, schema_name=schema_name)

    monkeypatch.setattr(MockProvider, "complete", complete)
    rows = [{"id": "A", "text": "本文Aです。", "ctx": "依頼"}, {"id": "B", "text": "本文Bです。"},
            {"id": "C", "text": "本文Cです。", "ctx": "依頼"}, {"id": "D", "text": "本文Dです。"}]
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    cli.main(["check", str(src), "--model", "mock", "--no-cache", "--out", str(out),
              "--context-field", "ctx", "--concurrency", "1"])
    # context のない行とある行の最初の1件を先に送り、そのあと同じ種類ごとに送る
    assert seen == ["B", "A", "D", "C"]
    assert [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()] == ["A", "B", "C", "D"]
