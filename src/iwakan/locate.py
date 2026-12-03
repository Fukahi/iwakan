"""ジャッジの引用から、本文中の文字位置を求める。

モデルに位置を数えさせず、原文のまま引用させる。位置は文字列一致で求める。
一致しなければ、空白を除き全角・半角を NFKC で正規化して探し直す。
それでも見つからなければ None を返す (呼び出し側で dropped_findings に数える)。
"""
from __future__ import annotations

import unicodedata


def _normalize_with_map(s: str) -> tuple[str, list[int]]:
    """正規化した文字列と、その各文字が元の何文字目から来たかの対応を返す。"""
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(s):
        if ch.isspace():
            continue
        n = unicodedata.normalize("NFKC", ch)
        for c in n:
            if c.isspace():
                continue
            out.append(c)
            idx.append(i)
    return "".join(out), idx


def _find_all(hay: str, needle: str) -> list[int]:
    res, i = [], hay.find(needle)
    while i != -1:
        res.append(i)
        i = hay.find(needle, i + 1)
    return res


def locate(text: str, quote: str, used: set[tuple[int, int]] | None = None) -> tuple[int, int] | None:
    """quote の位置 (start, end) を返す。

    同じ引用が複数回現れるときは、used にまだ入っていない最初の出現を返す。
    すべて使用済みなら最初の出現を返す。
    """
    if not quote:
        return None
    used = used or set()

    hits = [(s, s + len(quote)) for s in _find_all(text, quote)]
    if not hits:
        norm_text, tmap = _normalize_with_map(text)
        norm_quote, _ = _normalize_with_map(quote)
        if not norm_quote:
            return None
        for s in _find_all(norm_text, norm_quote):
            e = s + len(norm_quote) - 1
            start = tmap[s]
            end = tmap[e] + 1
            hits.append((start, end))
    if not hits:
        return None
    for h in hits:
        if h not in used:
            return h
    return hits[0]
