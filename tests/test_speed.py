"""速さと安定性の最適化 (チャンクの並列化、同時呼び出しの上限、分割数の最小化、既定の思考レベル) のテスト。"""
from __future__ import annotations

import random
import threading
import time

import pytest

import iwakan
from iwakan.cache import Cache
from iwakan.chunk import split
from iwakan.judge import Judge, JudgeError
from iwakan.providers import DEFAULT_JUDGE, make_provider
from iwakan.providers.agy import DEFAULT_AGY_MODEL
from iwakan.providers.base import ProviderError
from iwakan.providers.gemini import DEFAULT_TIMEOUT, THINKING_TIMEOUT, GeminiProvider
from iwakan.providers.mock import MockProvider

MAX = 200


def _para(i: int) -> str:
    return f"段落{i}では重なりを確かめます。" + "あ" * 120 + "。"


TEXT = "\n\n".join(_para(i) for i in range(6))


class SlowMock(MockProvider):
    """呼び出しごとに待つモック。同時に動いている呼び出しの最大数を記録する。"""

    def __init__(self, delay=0.15, delays=None, fail_on=None):
        super().__init__("mock-0")
        self.delay = delay
        self.delays = delays  # 本文に含まれる語 → 待ち時間
        self.fail_on = fail_on  # この語を含む本文では失敗する
        self.active = 0
        self.peak = 0
        self.sent: list[str] = []
        self._lock = threading.Lock()

    def complete(self, messages, schema, *, schema_name="result"):
        body = messages[-1]["content"]
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.sent.append(body)
        try:
            d = self.delay
            for word, w in (self.delays or {}).items():
                if word in body:
                    d = w
            time.sleep(d)
            if self.fail_on and self.fail_on in body:
                raise ProviderError("わざと失敗")
            return super().complete(messages, schema, schema_name=schema_name)
        finally:
            with self._lock:
                self.active -= 1


def test_chunks_run_in_parallel_within_limit():
    assert len(split(TEXT, MAX)) >= 4
    serial = Judge(provider=SlowMock(), cache=False, max_chars=MAX, max_concurrency=1)
    t = time.monotonic()
    r1 = serial.check(TEXT)
    t_serial = time.monotonic() - t

    prov = SlowMock()
    par = Judge(provider=prov, cache=False, max_chars=MAX, max_concurrency=2)
    t = time.monotonic()
    r2 = par.check(TEXT)
    t_par = time.monotonic() - t
    assert prov.peak == 2
    assert t_par < t_serial * 0.75
    assert r1.to_dict()["findings"] == r2.to_dict()["findings"]


def test_parallel_result_order_matches_serial_even_when_later_chunks_finish_first():
    n = len(split(TEXT, MAX))
    delays = {f"段落{i}": 0.02 * (6 - i) for i in range(6)}  # 後ろの段落ほど早く返る
    serial = Judge(provider=SlowMock(delays=delays), cache=False, max_chars=MAX, max_concurrency=1).check(TEXT)
    par = Judge(provider=SlowMock(delays=delays), cache=False, max_chars=MAX, max_concurrency=4).check(TEXT)
    assert par.meta["chunks"] == serial.meta["chunks"] == n
    assert par.to_dict()["findings"] == serial.to_dict()["findings"]
    starts = [f.start for f in par.findings]
    assert starts == sorted(starts) and len(starts) == 6
    for f in par.findings:
        assert TEXT[f.start:f.end] == "重なり"


def test_failed_chunk_raises_and_successful_chunks_are_not_resent(tmp_path):
    cache = Cache(tmp_path / "c.sqlite3")
    prov = SlowMock(delay=0.01, fail_on="段落1")
    judge = Judge(provider=prov, cache=cache, max_chars=MAX, max_concurrency=4)
    with pytest.raises(JudgeError, match="わざと失敗"):
        judge.check(TEXT)
    n = len(split(TEXT, MAX))
    assert len(prov.sent) == n  # 失敗しても、ほかのチャンクは送り終える
    prov.fail_on = None
    prov.sent.clear()
    r = judge.check(TEXT)
    assert len(prov.sent) == 1 and "段落1" in prov.sent[0]  # 送り直すのは失敗したチャンクだけ
    assert len(r.findings) == 6


def test_batch_and_chunks_together_stay_within_judge_limit():
    prov = SlowMock(delay=0.03)
    judge = Judge(provider=prov, cache=False, max_chars=MAX, max_concurrency=2)
    texts = [TEXT.replace("段落", f"文{k}の段落") for k in range(4)]
    out = iwakan.check_many(texts, concurrency=4, judge=judge)
    assert len(out) == 4 and all(len(r.findings) == 6 for r in out)
    assert prov.peak <= 2


def test_make_judge_and_check_many_pass_concurrency():
    j = iwakan.make_judge("mock", cache=False, concurrency=3)
    assert j.max_concurrency == 3
    assert iwakan.make_judge("mock", cache=False).max_concurrency == 4
    p = iwakan.make_judge(judges=["mock", "mock:mock-1"], cache=False, concurrency=2)
    assert [x.max_concurrency for x in p.judges] == [2, 2]


def test_cli_concurrency_reaches_judge(monkeypatch, tmp_path):
    from iwakan import cli

    seen = {}
    real = cli.make_judge

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(cli, "make_judge", spy)
    f = tmp_path / "a.txt"
    f.write_text("重なりがあります。", encoding="utf-8")
    assert cli.main(["check", str(f), "--model", "mock", "--no-cache", "--concurrency", "2", "--json"]) == 0
    assert seen["concurrency"] == 2


def test_fixed_response_mock_is_called_in_order():
    prov = MockProvider(responses=[{"findings": []}, {"findings": []}])
    assert Judge(provider=prov, cache=False, max_concurrency=8).max_concurrency == 1
    assert Judge(provider=MockProvider(), cache=False, max_concurrency=8).max_concurrency == 8


# ---------- 分割数の最小化 ----------

def _min_parts(lengths: list[int], limit: int) -> int:
    """段落をまたいで連続してまとめるときの最小の個数 (動的計画法)。"""
    n = len(lengths)
    best = [0] + [10**9] * n
    pos = [0]
    for ln in lengths:
        pos.append(pos[-1] + ln)
    for j in range(1, n + 1):
        for i in range(j):
            if pos[j] - pos[i] <= limit:
                best[j] = min(best[j], best[i] + 1)
    return best[n]


@pytest.mark.parametrize("seed", range(40))
def test_split_uses_minimum_number_of_chunks(seed):
    rnd = random.Random(seed)
    paras = ["あ" * rnd.randint(20, 590) + "。" for _ in range(rnd.randint(4, 30))]
    text = "\n\n".join(paras)
    chunks = split(text, 600)
    assert "".join(c.text for c in chunks) == text
    assert all(len(c.text) <= 600 for c in chunks)
    # 区切りの "\n\n" は前の段落に含まれる
    lengths = [len(p) + 2 for p in paras[:-1]] + [len(paras[-1])]
    if len(text) > 600:
        assert len(chunks) == _min_parts(lengths, 600)
    assert split(text, 600) == chunks  # 決定的


def test_split_balances_lengths_at_minimum_count():
    text = "\n\n".join("い" * 299 + "。" for _ in range(7))  # 7段落、合計約2,100字
    chunks = split(text, 2000)
    assert len(chunks) == 2
    a, b = (len(c.text) for c in chunks)
    assert abs(a - b) <= 302


def test_split_long_paragraph_still_respects_limit():
    text = "".join("う" * 90 + "。" for _ in range(50))  # 段落の区切りがない約4,550字
    chunks = split(text, 2000)
    assert "".join(c.text for c in chunks) == text
    assert len(chunks) == 3 and all(len(c.text) <= 2000 for c in chunks)
    assert all(c.text.endswith("。") for c in chunks)
    assert chunks[1].prev_paragraph  # 段落の途中から始まるときは、同じ段落の手前を添える


# ---------- 既定の思考レベル ----------

def test_default_thinking_level_is_medium_on_both_routes():
    assert DEFAULT_JUDGE == DEFAULT_AGY_MODEL == "gemini-4-neon-medium"


def test_default_gemini_body_sends_medium_without_temperature(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("IWAKAN_AGY_COMMAND", "iwakan-no-such-command")
    p = make_provider(None)
    assert isinstance(p, GeminiProvider)
    cfg = p.build_body([{"role": "user", "content": "x"}], {"type": "object"})["generationConfig"]
    assert cfg["thinkingConfig"] == {"thinkingLevel": "medium"}
    assert "temperature" not in cfg and "seed" not in cfg
    assert p.timeout == THINKING_TIMEOUT


def test_explicit_thinking_level_and_timeout():
    p = GeminiProvider("gemini-4-neon-xhigh", api_key="k")
    assert p.thinking_level == "xhigh" and p.timeout == THINKING_TIMEOUT
    assert GeminiProvider("gemini-2.5-flash", api_key="k").timeout == DEFAULT_TIMEOUT
    assert GeminiProvider("gemini-4-neon-low", api_key="k", timeout=10).timeout == 10
