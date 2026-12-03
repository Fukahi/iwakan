"""APIキーなしで処理の流れを確かめるためのモック。

いくつかの決まった言い回しを正規表現で拾うだけで、日本語の診断能力はない。
テストと、キーがない環境での動作確認に使う (iwakan check --model mock)。
"""
from __future__ import annotations

import re

from .base import Messages, Provider

_RULES: list[tuple[str, str, int, str, str]] = [
    # (正規表現, 分類, 重さ, 理由, 修正例)
    (r"出し直し(ました|た)?", "L1", 2, "技術文では「再デプロイ」が標準の用語。", "再デプロイしました"),
    (r"重なり", "L1", 2, "技術文では「重複」が標準の用語。", "重複"),
    (r"レバレッジして", "L4", 2, "日本語で言える語をカタカナ語にしている。", "活用して"),
    (r"\s?\((efficiency|performance|quality)\)", "L4", 1, "不要な英語の併記。", ""),
    (r"することを可能にします", "S1", 2, "翻訳調の構文。", "できます"),
    (r"ご質問ありがとうございます。", "D1", 2, "不要な前置き。", ""),
    (r"お役に立てれば幸いです。?", "D3", 1, "定型的な締め。", ""),
    (r"おっしゃられた", "R2", 2, "二重敬語。", "おっしゃった"),
    (r"\*\*[^*]+\*\*", "D4", 1, "会話や地の文に太字を持ち込んでいる。", ""),
]

_BODY_RE = re.compile(r"<本文>\n?(.*?)\n?</本文>", re.S)
_PAIR_RE = re.compile(r"<文章1>\n?(.*?)\n?</文章1>.*?<文章2>\n?(.*?)\n?</文章2>", re.S)
_CATS_RE = re.compile(r"^- ([A-Z]\d+) ", re.M)


def _hits(text: str, allowed: set[str] | None = None) -> list[dict]:
    out = []
    for pat, cat, sev, reason, sugg in _RULES:
        if allowed is not None and cat not in allowed:
            continue
        for m in re.finditer(pat, text):
            out.append(
                {"quote": m.group(0), "category": cat, "severity": sev, "reason": reason,
                 "suggestion": sugg, "confidence": 0.5}
            )
    return out


class MockProvider(Provider):
    name = "mock"

    def __init__(self, model: str = "mock-0", responses: list[dict] | None = None):
        self.model = model
        self.responses = list(responses) if responses else None  # テストで返す値を固定するとき
        self.calls: list[tuple[Messages, dict]] = []
        if self.responses is not None:
            self.max_concurrency = 1  # 返す値が呼ぶ順で決まるので、並列に呼ばない

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        self.calls.append((messages, schema))
        if self.responses is not None:
            return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        last = messages[-1]["content"]
        if "more_natural" in schema.get("properties", {}):
            m = _PAIR_RE.search(last)
            if not m:
                return {"more_natural": "tie"}
            a, b = len(_hits(m.group(1))), len(_hits(m.group(2)))
            return {"more_natural": "tie" if a == b else ("first" if a < b else "second")}
        m = _BODY_RE.search(last)
        text = m.group(1) if m else last
        allowed = set(_CATS_RE.findall(messages[0]["content"])) or None
        return {"findings": _hits(text, allowed)}
