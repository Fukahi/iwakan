"""引用の記号のゆれをそろえて位置を求める。前の段落からの引用を分けて数える。"""
from __future__ import annotations

from iwakan import Judge
from iwakan.locate import locate
from iwakan.providers.mock import MockProvider

TEXT = "彼は「さあ……」と言った――そして『終わり』。あ〜あ"


def _found(q):
    r = locate(TEXT, q)
    return TEXT[r[0]:r[1]] if r else None


def test_folds_ellipsis_dashes_quotes_and_wave_dash():
    assert _found("「さあ...」") == "「さあ……」"
    assert _found("さあ・・・") == "さあ……"
    assert _found("言った——そして") == "言った――そして"
    assert _found("「終わり」") == "『終わり』"
    assert _found("あ～あ") == "あ〜あ"


def test_folding_keeps_distinct_marks_apart():
    assert locate("A・B", "A.B") is None  # 1つだけの ・ はピリオドとそろえない
    assert locate("ラーメン", "ラ-メン") is None  # 長音符はダッシュとそろえない


def test_quote_from_previous_paragraph_is_counted_separately():
    prev = "前の段落にだけある言い回しです。" * 4
    body = "本文の段落はこちらです。" * 4
    finding = {"category": "L1", "severity": 2, "quote": "前の段落にだけある言い回し",
               "reason": "r", "suggestion": "s", "confidence": 0.9}
    p = MockProvider(responses=[{"findings": []}, {"findings": [finding]}])
    j = Judge(provider=p, cache=None, max_chars=70)
    r = j.check(prev + "\n\n" + body)
    assert r.meta["chunks"] == 2
    assert r.meta["dropped_findings"] == 1 and r.meta["dropped_prev_paragraph"] == 1
