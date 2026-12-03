"""2140142 のレビューで直した点のテスト。"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import iwakan
from iwakan import cli
from iwakan.cache import Cache
from iwakan.judge import Judge
from iwakan.providers import _http
from iwakan.providers.gemini import GeminiProvider
from iwakan.providers.mock import MockProvider
from iwakan.providers.base import ProviderError

ROOT = Path(__file__).resolve().parents[1]
OK = {"candidates": [{"content": {"parts": [{"text": '{"findings": []}'}]}}]}


def test_gemini_seed_retry_uses_the_setting_this_request_sent(monkeypatch):
    p = GeminiProvider("gemini-2.5-flash", api_key="k")
    sent = []

    def post(body):
        has_seed = "seed" in body["generationConfig"]
        sent.append(has_seed)
        if has_seed:
            p._use_seed = False  # 並列の別の呼び出しが、先に seed を外したのと同じ状態
            raise _http.HTTPError(400, "Invalid JSON payload: unknown field seed", "u")
        return OK

    monkeypatch.setattr(p, "_post", post)
    assert p.complete([{"role": "user", "content": "x"}], {"type": "object"}) == {"findings": []}
    assert sent == [True, False]


def test_gemini_seed_retry_is_not_used_for_other_400(monkeypatch):
    p = GeminiProvider("gemini-2.5-flash", api_key="k")

    def post(body):
        raise _http.HTTPError(400, "bad request", "u")

    monkeypatch.setattr(p, "_post", post)
    try:
        p.complete([{"role": "user", "content": "x"}], {"type": "object"})
    except _http.ProviderError as e:
        assert "bad request" in str(e)
    else:
        raise AssertionError("例外が出ませんでした")
    assert p._use_seed is True


class ThreadRecorder(MockProvider):
    def __init__(self):
        super().__init__("mock-0")
        self.threads: set[int] = set()
        self._lock = threading.Lock()

    def complete(self, messages, schema, *, schema_name="result"):
        with self._lock:
            self.threads.add(threading.get_ident())
        time.sleep(0.01)
        return super().complete(messages, schema, schema_name=schema_name)


def _long(k: int) -> str:
    return "\n\n".join(f"文{k}の段落{i}は重なりがあります。" + "あ" * 150 + "。" for i in range(6))


def test_chunk_threads_are_shared_per_judge():
    prov = ThreadRecorder()
    judge = Judge(provider=prov, cache=False, max_chars=200, max_concurrency=6)
    before = threading.active_count()
    out = iwakan.check_many([_long(k) for k in range(6)], concurrency=6, judge=judge)
    assert all(r.meta["chunks"] >= 5 and len(r.findings) == 6 for r in out)
    # チャンクを送るのは、ジャッジが共有する上限の数のスレッドだけ (行ごとにプールを作らない)
    assert len(prov.threads) <= 6
    assert threading.active_count() - before <= 6
    judge.close()
    assert judge.check(_long(9)).meta["chunks"] >= 5  # 閉じたあとも使える
    judge.close()


def test_findings_with_empty_elements_are_not_cached(tmp_path):
    prov = MockProvider(responses=[{"findings": [{}, {"quote": "", "category": "L1"}]}])
    judge = Judge(provider=prov, cache=Cache(tmp_path / "c.sqlite3"))
    r1 = judge.check("重なりがある。")
    r2 = judge.check("重なりがある。")
    assert len(prov.calls) == 2  # 引用のない要素を含む応答はキャッシュしない
    assert r1.findings == [] and r1.meta["dropped_findings"] == 2 and r2.meta["cached"] is False


def test_jsonl_row_without_text_field_is_an_error(tmp_path, capsys):
    f = tmp_path / "in.jsonl"
    f.write_text('{"body": "重なりがある"}\n{"text": "重なりがある"}\n', encoding="utf-8")
    out = tmp_path / "out.jsonl"
    rc = cli.main(["check", str(f), "--model", "mock", "--no-cache", "--out", str(out), "--fail-on", "3"])
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert "列 text がありません" in rows[0]["error"] and "findings" in rows[1]
    assert rc == 2
    one = tmp_path / "one.jsonl"
    one.write_text('{"body": "重なりがある"}\n', encoding="utf-8")
    assert cli.main(["check", str(one), "--model", "mock", "--no-cache"]) == 2  # すべての行が失敗


def test_rules_json_output_inside_input_directory_can_be_rerun(tmp_path):
    d = tmp_path / "reports"
    d.mkdir()
    src = tmp_path / "in.jsonl"
    src.write_text('{"text": "重なりがある"}\n', encoding="utf-8")
    assert cli.main(["check", str(src), "--model", "mock", "--no-cache", "--out", str(d / "a.jsonl")]) == 0
    rules = d / "rules.json"
    assert cli.main(["rules", str(d), "--format", "json", "--out", str(rules)]) == 0
    first = json.loads(rules.read_text(encoding="utf-8"))
    assert cli.main(["rules", str(d), "--format", "json", "--out", str(rules)]) == 0
    second = json.loads(rules.read_text(encoding="utf-8"))
    assert first["texts"] == second["texts"] == 1 and second["skipped_rows"] == 0
    # 直接指定したファイルは、rules の出力でも上書きしない
    assert cli.main(["rules", str(rules), "--format", "json", "--out", str(rules)]) != 0


def test_lite_skill_does_not_send_text_without_a_chosen_judge():
    skill = (ROOT / "lite" / "skill" / "iwakan-lite" / "SKILL.md").read_text(encoding="utf-8")
    assert "本文をこの会話の外へ送らない" in skill
    assert "--model <送り先>" in skill and "自動の選択に任せない" in skill


# ---------- OpenAI 互換経路: 出力の上限で応答が空になるとき ----------

from iwakan.providers.openai_compat import MAX_TOKENS_CAP, OpenAICompatProvider  # noqa: E402

GEMINI_COMPAT = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _resp(content: str, finish: str = "stop") -> dict:
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


def _compat(monkeypatch, handler):
    monkeypatch.setenv("IWAKAN_API_KEY", "k")
    p = OpenAICompatProvider("gemini-4-neon", base_url=GEMINI_COMPAT, max_tokens=4096)
    sent = []

    def post(body):
        tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        sent.append(tokens)
        return handler(body, tokens)

    monkeypatch.setattr(p, "_post", post)
    return p, sent


MSG = [{"role": "user", "content": "x"}]


def test_compat_raises_output_limit_when_thinking_uses_it_up(monkeypatch):
    p, sent = _compat(monkeypatch, lambda b, t: _resp("", "length") if t < 16384 else _resp('{"findings": []}'))
    assert p.complete(MSG, {"type": "object"}) == {"findings": []}
    assert sent == [4096, 16384]
    sent.clear()
    assert p.complete(MSG, {"type": "object"}) == {"findings": []}
    assert sent == [16384]  # 上げた上限を次の呼び出しでも使う


def test_compat_raise_stops_at_cap(monkeypatch):
    p, sent = _compat(monkeypatch, lambda b, t: _resp('{"findings": [', "length"))
    try:
        p.complete(MSG, {"type": "object"})
    except ProviderError:
        pass
    else:
        raise AssertionError("例外が出ませんでした")
    assert max(sent) == MAX_TOKENS_CAP and sent[:3] == [4096, 16384, MAX_TOKENS_CAP]


def test_compat_server_rejecting_large_limit_keeps_old_behaviour(monkeypatch):
    def handler(body, tokens):
        if tokens > 4096:
            raise _http.HTTPError(400, "max_tokens is too large", "u")
        return _resp("", "length")

    p, sent = _compat(monkeypatch, handler)
    try:
        p.complete(MSG, {"type": "object"})
    except ProviderError:
        pass
    else:
        raise AssertionError("例外が出ませんでした")
    assert p._can_raise_tokens is False and p.max_tokens == 4096
    assert sent.count(16384) == 1  # 一度断られたら、もう上げない


def test_compat_normal_answer_is_sent_once(monkeypatch):
    p, sent = _compat(monkeypatch, lambda b, t: _resp('{"findings": []}'))
    assert p.complete(MSG, {"type": "object"}) == {"findings": []} and sent == [4096]


def test_compat_raise_works_with_max_completion_tokens(monkeypatch):
    def handler(body, tokens):
        if "max_tokens" in body:
            raise _http.HTTPError(400, "use max_completion_tokens instead", "u")
        return _resp("", "length") if tokens < 16384 else _resp('{"findings": []}')

    p, sent = _compat(monkeypatch, handler)
    assert p.complete(MSG, {"type": "object"}) == {"findings": []}
    assert p._token_param == "max_completion_tokens" and p.max_tokens == 16384
