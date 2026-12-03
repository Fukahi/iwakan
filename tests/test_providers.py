"""プロバイダが送る内容と、応答の読み取り。HTTP は差し替え、外部には送らない。"""
import json

import pytest

from iwakan.providers import (
    AnthropicProvider,
    GeminiProvider,
    MockProvider,
    OpenAICompatProvider,
    ProviderError,
    family_of,
    make_provider,
    parse_spec,
)
from iwakan.providers import _http
from iwakan.schema import judge_output_schema

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "<本文>\nテスト\n</本文>"}]
SCHEMA = judge_output_schema(["L1", "S2"])
OK = {"findings": []}


class Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, body, headers=None, **kw):
        self.calls.append((url, body, headers))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def openai_resp(content):
    return {"choices": [{"message": {"content": content}}]}


def test_openai_sends_schema_temp0_seed(monkeypatch):
    rec = Recorder([openai_resp(json.dumps(OK))])
    monkeypatch.setattr(_http, "post_json", rec)
    p = OpenAICompatProvider("gpt-x", api_key="k")
    assert p.complete(MSGS, SCHEMA) == OK
    url, body, headers = rec.calls[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert body["temperature"] == 0 and body["seed"] == 0
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert headers["Authorization"] == "Bearer k"


def test_openai_falls_back_when_params_rejected(monkeypatch):
    err = _http.HTTPError(400, "unsupported parameter", "u")
    rec = Recorder([err, err, err, openai_resp("```json\n" + json.dumps(OK) + "\n```")])
    monkeypatch.setattr(_http, "post_json", rec)
    p = OpenAICompatProvider("local", base_url="http://localhost:11434/v1")
    assert p.complete(MSGS, SCHEMA) == OK
    last = rec.calls[-1][1]
    assert "response_format" not in last and "seed" not in last and last["temperature"] == 0
    assert "Authorization" not in (rec.calls[-1][2] or {})
    assert p.name == "openai-compat"


def test_openai_json_retry_once(monkeypatch):
    rec = Recorder([_http.HTTPError(400, "x", "u")] * 3 + [openai_resp("すみません"), openai_resp(json.dumps(OK))])
    monkeypatch.setattr(_http, "post_json", rec)
    p = OpenAICompatProvider("local", base_url="http://x/v1")
    assert p.complete(MSGS, SCHEMA) == OK
    assert rec.calls[-1][1]["messages"][-1]["role"] == "user"
    assert "JSON" in rec.calls[-1][1]["messages"][-1]["content"]


def test_openai_json_retry_gives_up(monkeypatch):
    rec = Recorder([_http.HTTPError(400, "x", "u")] * 3 + [openai_resp("だめ"), openai_resp("まだだめ")])
    monkeypatch.setattr(_http, "post_json", rec)
    with pytest.raises(ProviderError):
        OpenAICompatProvider("local", base_url="http://x/v1").complete(MSGS, SCHEMA)


def test_openai_requires_key_for_official_endpoint():
    with pytest.raises(ProviderError):
        OpenAICompatProvider("gpt-x")


def test_anthropic_forced_tool(monkeypatch):
    rec = Recorder([{"content": [{"type": "tool_use", "name": "report_findings", "input": OK}]}])
    monkeypatch.setattr(_http, "post_json", rec)
    p = AnthropicProvider("claude-x", api_key="k")
    assert p.complete(MSGS, SCHEMA, schema_name="report_findings") == OK
    url, body, headers = rec.calls[0]
    assert url.endswith("/v1/messages")
    assert body["temperature"] == 0 and body["system"] == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert all(m["role"] != "system" for m in body["messages"])
    assert body["tool_choice"] == {"type": "tool", "name": "report_findings"}
    assert body["tools"][0]["input_schema"] == SCHEMA
    assert headers["x-api-key"] == "k" and "anthropic-version" in headers


def test_gemini_schema_and_seed_fallback(monkeypatch):
    ok = {"candidates": [{"content": {"parts": [{"text": json.dumps(OK)}]}}]}
    rec = Recorder([_http.HTTPError(400, "Unknown name \"seed\"", "u"), ok])
    monkeypatch.setattr(_http, "post_json", rec)
    p = GeminiProvider("gemini-x", api_key="k")
    assert p.complete(MSGS + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}], SCHEMA) == OK
    first, second = rec.calls[0][1], rec.calls[1][1]
    assert first["generationConfig"]["seed"] == 0 and "seed" not in second["generationConfig"]
    cfg = second["generationConfig"]
    assert cfg["temperature"] == 0 and cfg["responseMimeType"] == "application/json"
    dumped = json.dumps(cfg["responseSchema"])
    assert "additionalProperties" not in dumped
    sev = cfg["responseSchema"]["properties"]["findings"]["items"]["properties"]["severity"]
    assert sev == {"type": "integer", "minimum": 1, "maximum": 3}
    assert second["systemInstruction"]["parts"][0]["text"] == "sys"
    assert [c["role"] for c in second["contents"]] == ["user", "model", "user"]
    assert rec.calls[1][2]["x-goog-api-key"] == "k"


def test_parse_spec_and_family():
    assert parse_spec("anthropic:claude-x") == ("anthropic", "claude-x")
    assert parse_spec("claude-sonnet-5-5") == ("anthropic", "claude-sonnet-5-5")
    assert parse_spec("gemini-2.5-flash") == ("gemini", "gemini-2.5-flash")
    assert parse_spec("qwen2.5:7b") == ("openai", "qwen2.5:7b")
    assert parse_spec("mock") == ("mock", "mock-0")
    assert family_of("openai/gpt-4o") == "openai"
    assert family_of("meta-llama/Llama-3.1-8B") == "meta"
    assert family_of("o3-mini") == "openai"
    assert family_of("something") == "unknown"


def test_make_provider_env_detection(monkeypatch):
    with pytest.raises(ProviderError):
        make_provider()
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert isinstance(make_provider(), OpenAICompatProvider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert isinstance(make_provider(), AnthropicProvider)
    # 標準の判定役は Gemini (思考レベル medium)。キーがあればほかより優先する
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    p = make_provider()
    assert isinstance(p, GeminiProvider)
    assert (p.model, p.thinking_level, p.label) == ("gemini-4-neon", "medium", "gemini:gemini-4-neon-medium")
    p = make_provider("llama3", base_url="http://localhost:11434/v1")
    assert isinstance(p, OpenAICompatProvider) and p.base_url == "http://localhost:11434/v1"
    assert isinstance(make_provider("mock"), MockProvider)


def test_parse_json_lenient():
    assert _http.parse_json_lenient('前置き {"a": 1} 後ろ') == {"a": 1}
    with pytest.raises(ValueError):
        _http.parse_json_lenient("JSONではない")


def test_gemini_thinking_level_from_model_name(monkeypatch):
    rec = Recorder([{"candidates": [{"content": {"parts": [{"text": json.dumps(OK)}]}}]}])
    monkeypatch.setattr(_http, "post_json", rec)
    p = GeminiProvider("gemini-4-neon-xhigh", api_key="k")
    assert p.complete(MSGS, SCHEMA) == OK
    url, body, _ = rec.calls[0]
    assert url.endswith("/models/gemini-4-neon:generateContent")
    cfg = body["generationConfig"]
    assert cfg["thinkingConfig"] == {"thinkingLevel": "xhigh"}
    assert "temperature" not in cfg and "seed" not in cfg
    assert p.params == {"thinking_level": "xhigh"}
    # 末尾が思考レベルでないモデル名はそのまま
    assert GeminiProvider("gemini-2.5-flash-lite", api_key="k").thinking_level is None
