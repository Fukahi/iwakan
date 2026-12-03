"""プロンプト 0.4.0 (選んだときだけ使う)。既定の 0.3.0 は変わらない。"""
from __future__ import annotations

import hashlib
import json

import yaml
from importlib import resources

from iwakan.prompt import DEFAULT_PROMPT_VERSION, build_messages
from iwakan.taxonomy import load_taxonomy


def _hash(version, context):
    t = load_taxonomy()
    active, _ = t.active(has_context=context is not None)
    m, s = build_messages(t, active, "本文です。", context, version=version)
    return hashlib.sha256(json.dumps([m, s], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def test_default_prompt_is_unchanged():
    # 0.3.0 で送る内容が1文字でも変われば、キャッシュも判定結果も変わる。分類表を変えたときはこの値を更新する
    assert DEFAULT_PROMPT_VERSION == "0.3.0"
    assert _hash("0.3.0", None) == "7588f9747bb265ba1162ae0552991fb56100e7d8397738b123bdb3951fbdebbf"
    assert _hash("0.3.0", "友人とのチャット") == "fdb24a63ad5c41a1393e8a8adbd8fc06742b12048a5956b651f2fb29621a7169"


def test_040_examples_do_not_repeat_the_taxonomy():
    t = load_taxonomy()
    bad = {e["bad"] if isinstance(e, dict) else e for c in t.categories for e in c.examples}
    assert len(bad) >= 10
    base = resources.files("iwakan.resources").joinpath("prompts", "0.4.0", "examples.yaml")
    ex = yaml.safe_load(base.read_text(encoding="utf-8"))["examples"]
    assert ex
    for e in ex:
        assert not any(b.rstrip("。") in e["text"] or e["text"].rstrip("。") in b for b in bad if b)
    # 送れること
    active, _ = t.active(has_context=True)
    msgs, _ = build_messages(t, active, "本文です。", "場面", version="0.4.0")
    assert msgs[0]["role"] == "system" and len(msgs) > 3
