"""2回目のレビュー指摘の修正の確認: キーの送り先、--out の上書き、--fail-on とエラー、不正な応答のキャッシュ。"""
import json

import pytest

from iwakan import cli
from iwakan.cache import Cache
from iwakan.judge import JudgeError
from iwakan.providers import OpenAICompatProvider, make_provider
from iwakan.providers import _http

from conftest import fixed_judge


# ---------- --base-url の接続先に OPENAI_API_KEY を送らない ----------

def _sent_headers(monkeypatch, prov):
    seen = {}

    def fake(url, body, headers=None, **k):
        seen["url"], seen["headers"] = url, dict(headers or {})
        return {"choices": [{"message": {"content": '{"findings": []}'}}]}

    monkeypatch.setattr(_http, "post_json", fake)
    prov.complete([{"role": "user", "content": "x"}], {"type": "object"}, schema_name="r")
    return seen


def test_base_url_does_not_receive_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.delenv("IWAKAN_API_KEY", raising=False)
    seen = _sent_headers(monkeypatch, make_provider("local-model", base_url="http://localhost:11434/v1"))
    assert "Authorization" not in seen["headers"]


def test_base_url_uses_iwakan_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setenv("IWAKAN_API_KEY", "compat-key")
    seen = _sent_headers(monkeypatch, make_provider("m", base_url="http://other.example/v1"))
    assert seen["headers"]["Authorization"] == "Bearer compat-key"


def test_api_key_env_selects_variable(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setenv("MY_ROUTER_KEY", "router-key")
    seen = _sent_headers(monkeypatch, make_provider("m", base_url="http://other.example/v1", api_key_env="MY_ROUTER_KEY"))
    assert seen["headers"]["Authorization"] == "Bearer router-key"


def test_openai_itself_still_gets_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    seen = _sent_headers(monkeypatch, OpenAICompatProvider("gpt-4.1-mini"))
    assert seen["headers"]["Authorization"] == "Bearer sk-openai-secret"


# ---------- --out に入力と同じファイルを指定したら止める ----------

def test_out_same_as_input_is_refused(tmp_path, capsys):
    src = tmp_path / "in.jsonl"
    original = '{"text": "指摘を直して、dev に出し直しました。", "id": "a", "extra": 1}\n'
    src.write_text(original, encoding="utf-8")
    rc = cli.main(["check", str(src), "--model", "mock", "--no-cache", "--out", str(src)])
    assert rc != 0
    assert src.read_text(encoding="utf-8") == original


def test_out_same_as_input_via_symlink_is_refused(tmp_path):
    src = tmp_path / "in.jsonl"
    original = '{"text": "あ"}\n'
    src.write_text(original, encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(src)
    rc = cli.main(["check", str(src), "--model", "mock", "--no-cache", "--out", str(link)])
    assert rc != 0 and src.read_text(encoding="utf-8") == original


def test_rules_out_same_as_input_is_refused(tmp_path):
    src = tmp_path / "r.jsonl"
    original = '{"text": "あ", "findings": []}\n'
    src.write_text(original, encoding="utf-8")
    rc = cli.main(["rules", str(src), "--out", str(src)])
    assert rc != 0 and src.read_text(encoding="utf-8") == original


# ---------- --fail-on では、判定できなかった行があれば失敗にする ----------

def test_fail_on_with_partial_errors_exits_2(tmp_path, monkeypatch, capsys):
    from iwakan.judge import Judge

    real = Judge.check

    def flaky(self, text, *a, **k):
        if text == "壊れる":
            raise JudgeError("判定できませんでした")
        return real(self, text, *a, **k)

    monkeypatch.setattr(Judge, "check", flaky)
    src = tmp_path / "in.jsonl"
    src.write_text('{"text": "壊れる"}\n{"text": "自然な文です。"}\n', encoding="utf-8")
    rc = cli.main(["check", str(src), "--model", "mock", "--no-cache", "--fail-on", "2"])
    rows = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert len(rows) == 2 and rc == 2


def test_without_fail_on_partial_errors_still_exit_0(tmp_path, monkeypatch, capsys):
    from iwakan.judge import Judge

    real = Judge.check

    def flaky(self, text, *a, **k):
        if text == "壊れる":
            raise JudgeError("判定できませんでした")
        return real(self, text, *a, **k)

    monkeypatch.setattr(Judge, "check", flaky)
    src = tmp_path / "in.jsonl"
    src.write_text('{"text": "壊れる"}\n{"text": "自然な文です。"}\n', encoding="utf-8")
    assert cli.main(["check", str(src), "--model", "mock", "--no-cache"]) == 0


# ---------- 不正な応答はキャッシュに残さない ----------

def test_invalid_response_is_not_cached(tmp_path):
    cache = Cache(tmp_path / "c.sqlite3")
    j, prov = fixed_judge([{"oops": 1}, {"findings": []}], cache=cache)
    with pytest.raises(JudgeError):
        j.check("自然な文です。")
    r = j.check("自然な文です。")  # 2回目はモデルを呼び直して成功する
    assert len(prov.calls) == 2 and r.findings == []


def test_invalid_entry_already_in_cache_is_ignored(tmp_path):
    cache = Cache(tmp_path / "c.sqlite3")
    j, prov = fixed_judge([{"findings": []}], cache=cache)
    j.check("自然な文です。")
    key = next(iter(_all_keys(cache)))
    cache.set(key, {"oops": 1})  # 以前の版で保存された不正な応答
    r = j.check("自然な文です。")
    assert len(prov.calls) == 2 and r.findings == []


def _all_keys(cache):
    with cache._lock:
        return [row[0] for row in cache._con.execute("SELECT key FROM responses")]
