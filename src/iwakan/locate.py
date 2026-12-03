"""ジャッジの引用から、本文中の文字位置を求める。

モデルに位置を数えさせず、原文のまま引用させる。位置は文字列一致で求める。
一致しなければ、空白を除き全角・半角を NFKC で正規化して探し直す。
それでも一致しなければ、記号のゆれ (ダッシュ、引用符、波ダッシュ、『』、三点リーダーの数) をそろえて探し直す。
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


# 記号のゆれをそろえる (位置の特定にだけ使い、本文や引用は書き換えない)。長音符「ー」はそろえない
_FOLD = str.maketrans({
    **{c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2500\u2501"},
    **{c: '"' for c in "\u201c\u201d\u201e\u201f\u2033\u301d\u301e\u301f"},
    **{c: "'" for c in "\u2018\u2019\u201a\u201b\u2032"},
    "\u301c": "~",  # 〜 (～ は NFKC で ~ になる)
    "\u300e": "\u300c",  # 『 → 「
    "\u300f": "\u300d",  # 』 → 」
})
_DOTS = ".\u30fb"  # . と ・ (… は NFKC で ... になる)


def _fold_with_map(s: str, idx: list[int]) -> tuple[str, list[int], list[int]]:
    """正規化済みの文字列の記号をそろえ、各文字の元の開始・終了位置を返す。

    . と ・ が2つ以上続くところは1文字にまとめる (……、...、・・・ をそろえる)。1つだけの ・ はそのまま。
    """
    t = s.translate(_FOLD)
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i = 0
    while i < len(t):
        j = i
        while j < len(t) and t[j] in _DOTS:
            j += 1
        if j - i >= 2:
            out.append("\u2026")
            starts.append(idx[i])
            ends.append(idx[j - 1] + 1)
            i = j
            continue
        out.append(t[i])
        starts.append(idx[i])
        ends.append(idx[i] + 1)
        i += 1
    return "".join(out), starts, ends


def _find_all(hay: str, needle: str) -> list[int]:
    res, i = [], hay.find(needle)
    while i != -1:
        res.append(i)
        i = hay.find(needle, i + 1)
    return res


class Locator:
    """1つの本文から何度も引用を探すときに使う。正規化した本文は最初に必要になったとき1回だけ作る。"""

    def __init__(self, text: str):
        self.text = text
        self._norm: tuple[str, list[int]] | None = None
        self._fold: tuple[str, list[int], list[int]] | None = None

    def _normalized(self) -> tuple[str, list[int]]:
        if self._norm is None:
            self._norm = _normalize_with_map(self.text)
        return self._norm

    def _folded(self) -> tuple[str, list[int], list[int]]:
        if self._fold is None:
            self._fold = _fold_with_map(*self._normalized())
        return self._fold

    def find(self, quote: str, used: set[tuple[int, int]] | None = None) -> tuple[tuple[int, int], str] | None:
        """(位置, 見つけた段階) を返す。段階は "exact" (そのまま)、"nfkc" (正規化)、"folded" (記号をそろえた)。"""
        if not quote:
            return None
        hits = [(s, s + len(quote)) for s in _find_all(self.text, quote)]
        stage = "exact"
        if not hits:
            norm_quote, _ = _normalize_with_map(quote)
            if not norm_quote:
                return None
            norm_text, tmap = self._normalized()
            stage = "nfkc"
            for s in _find_all(norm_text, norm_quote):
                hits.append((tmap[s], tmap[s + len(norm_quote) - 1] + 1))
            if not hits:
                fold_text, starts, ends = self._folded()
                fold_quote, _, _ = _fold_with_map(norm_quote, list(range(len(norm_quote))))
                stage = "folded"
                for s in _find_all(fold_text, fold_quote):
                    hits.append((starts[s], ends[s + len(fold_quote) - 1]))
        if not hits:
            return None
        used = used or set()
        for h in hits:
            if h not in used:
                return h, stage
        return hits[0], stage


def locate(text: str, quote: str, used: set[tuple[int, int]] | None = None) -> tuple[int, int] | None:
    """quote の位置 (start, end) を返す。

    同じ引用が複数回現れるときは、used にまだ入っていない最初の出現を返す。
    すべて使用済みなら最初の出現を返す。
    """
    found = Locator(text).find(quote, used)
    return found[0] if found else None
