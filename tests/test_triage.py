"""2段階の判定 (--triage-model)。既定では使わない。"""
from __future__ import annotations

from iwakan import Judge, make_judge
from iwakan.judge import JudgeError
from iwakan.providers.base import Provider

PARAS = ["一つ目の段落は自然な文です。" * 3, "出し直しました。" * 5, "三つ目の段落も自然な文です。" * 3]
TEXT = "\n\n".join(PARAS)


class _P(Provider):
    """本文に「出し直し」があれば指摘する。fail=True なら必ず失敗する。"""

    def __init__(self, model, fail=False, flag_all=False):
        self.name, self.model, self.fail, self.flag_all, self.seen = "fake", model, fail, flag_all, []

    def complete(self, messages, schema, *, schema_name="result"):
        body = messages[-1]["content"].split("<本文>")[-1]
        self.seen.append(body)
        if self.fail:
            from iwakan.providers.base import ProviderError

            raise ProviderError("down")
        if "出し直し" in body or self.flag_all:
            return {"findings": [{"quote": "出し直しました", "category": "L1", "severity": 2, "reason": "r",
                                  "suggestion": "再デプロイしました", "confidence": 0.9}]}
        return {"findings": []}


def _judges(triage_provider, audit=0.0, main=None):
    main = main or _P("main")
    t = Judge(provider=triage_provider, cache=None, max_concurrency=1)
    j = Judge(provider=main, cache=None, max_chars=60, max_concurrency=1, triage=t, triage_audit=audit)
    return j, main


def test_clean_chunks_skip_the_main_model():
    j, main = _judges(_P("light"))
    r = j.check(TEXT)
    assert r.meta["chunks"] == 3 and len(main.seen) == 1 and "出し直し" in main.seen[0].split("<本文>")[-1]
    tri = r.meta["triage"]
    assert (tri["escalated"], tri["skipped"], tri["errors"]) == (1, 2, 0) and tri["model"] == "fake:light"
    assert [f.category for f in r.findings] == ["L1"]
    assert r.meta["usage"]["calls"] == 4  # 軽いモデル3回 + 本命1回


def test_triage_error_escalates():
    j, main = _judges(_P("light", fail=True))
    r = j.check(TEXT)
    assert len(main.seen) == 3 and r.meta["triage"]["errors"] == 3


def test_findings_come_only_from_the_main_model():
    j, main = _judges(_P("light", flag_all=True))
    r = j.check(TEXT)
    assert len(main.seen) == 3 and len(r.findings) == 1  # 軽いモデルの指摘はそのまま使わない


def test_audit_is_deterministic_and_counts_misses():
    j, main = _judges(_P("light"), audit=1.0)
    r = j.check(TEXT)
    tri = r.meta["triage"]
    assert len(main.seen) == 3 and tri["audited"] == 2 and tri["audit_missed"] == 0
    j2, main2 = _judges(_P("light", flag_all=False), audit=1.0, main=_P("main", flag_all=True))
    r2 = j2.check(TEXT)
    assert r2.meta["triage"]["audit_missed"] == 2


def test_off_by_default():
    j = make_judge("mock", cache=False)
    assert j.triage is None
    assert "triage" not in j.check("出し直しました。").meta


def test_make_judge_shares_one_triage_judge_in_a_panel():
    p = make_judge(judges=["mock", "mock"], cache=False, triage_model="mock")
    assert p.judges[0].triage is p.judges[1].triage
    r = p.check("出し直しました。自然な文です。")
    assert r.meta["triage"]["chunks"] == 1


def test_cli_triage_and_estimate(capsys):
    import json

    from iwakan import cli

    assert cli.main(["check", "出し直しました。", "--model", "mock", "--triage-model", "mock", "--json", "--no-cache"]) in (0, 1)
    out = json.loads(capsys.readouterr().out)
    assert out["meta"]["triage"]["model"] == "mock:mock-0"
    cli.main(["estimate", "本文です。", "--model", "mock", "--json"])
    base = json.loads(capsys.readouterr().out)
    cli.main(["estimate", "本文です。", "--model", "mock", "--triage-model", "mock", "--prompt-version", "0.4.0", "--json"])
    est = json.loads(capsys.readouterr().out)
    assert est["calls"] == 2 * base["calls"]  # 上限で見積もる
    assert est["fixed_tokens_per_call"] < base["fixed_tokens_per_call"]
