"""リプレイ型プロバイダ: 1回目はプロンプトを書き出して止まり、応答を置くと読み込む。"""
import json

import pytest

from iwakan import cli
from iwakan.providers import make_provider
from iwakan.providers.replay import PendingResponses, ReplayProvider

TEXT = "テストを直して、dev に出し直しました。設定も直して、本番にも出し直しました。"


def test_replay_roundtrip(tmp_path, capsys):
    folder = tmp_path / "replay"
    args = ["check", TEXT, "--model", f"replay:{folder}", "--json", "--no-cache"]
    assert cli.main(args) == 2
    assert "応答待ち" in capsys.readouterr().err
    (prompt,) = folder.glob("*.prompt.json")
    p = json.loads(prompt.read_text(encoding="utf-8"))
    assert p["messages"][0]["role"] == "system" and TEXT in p["messages"][-1]["content"]
    f = {"quote": "出し直しました", "category": "L1", "severity": 2, "reason": "r", "suggestion": "再デプロイしました",
         "confidence": 0.9}
    resp = {"findings": [f, dict(f), dict(f, quote="本文にない引用")]}
    prompt.with_name(prompt.name.replace(".prompt.", ".response.")).write_text(json.dumps(resp, ensure_ascii=False),
                                                                              encoding="utf-8")
    assert cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    spans = [(x["start"], x["end"]) for x in out["findings"]]
    assert spans == [(13, 20), (32, 39)]  # 同じ引用は出現順に別の箇所へ
    assert all(TEXT[s:e] == "出し直しました" for s, e in spans)
    assert out["meta"]["dropped_findings"] == 1
    assert out["meta"]["judge"].startswith("replay")


def test_replay_spec_and_bad_response(tmp_path):
    p = make_provider(f"replay:{tmp_path}")
    assert isinstance(p, ReplayProvider)
    msgs = [{"role": "user", "content": "x"}]
    with pytest.raises(PendingResponses):
        p.complete(msgs, {"type": "object"})
    (tmp_path / f"{p.key(msgs, {'type': 'object'})}.response.json").write_text("[]", encoding="utf-8")
    with pytest.raises(Exception):
        p.complete(msgs, {"type": "object"})
