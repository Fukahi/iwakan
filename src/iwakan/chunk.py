"""長文の分割。

段落の境界で約2,000字ごとに分け、直前の段落を文脈として添える。
1段落が上限を超えるときは、文末 (。！？!? と、その後ろの閉じかっこ「」』）など」、または改行) で分ける。
分割数は境界で切れる範囲で最小にし、そのうえで長さがなるべく均等になるように分ける
(上限を少し超えるだけの本文が「2,000字 + 数十字」に割れない)。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_MAX_CHARS = 2000

_PARA_RE = re.compile(r"\n[ \t　]*\n")
# 文末記号の後ろに閉じかっこが続くときは、閉じかっこの後ろで切る (「……です。」の内側で切らない)
_SENT_RE = re.compile(r"""[。！？!?]+[」』）)】〕〉》\]”’"']*|\n""")


@dataclass(frozen=True)
class Chunk:
    start: int  # 本文中の開始位置
    text: str
    prev_paragraph: str | None  # 直前の段落 (診断の対象外。文脈として渡す)

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def _spans(text: str, regex: re.Pattern) -> list[tuple[int, int]]:
    """regex の位置で区切った (start, end) の列。区切り文字はどちらかの区間に含める。"""
    spans, pos = [], 0
    for m in regex.finditer(text):
        end = m.end()
        if end > pos:
            spans.append((pos, end))
            pos = end
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans


def _split_long(start: int, end: int, text: str, max_chars: int, limit: int | None = None) -> list[tuple[int, int]]:
    limit = limit or max_chars
    out: list[tuple[int, int]] = []
    sents = [(start + s, start + e) for s, e in _spans(text[start:end], _SENT_RE)]
    cur_s = None
    cur_e = None
    for s, e in sents:
        if e - s > max_chars:  # 文末のない長い文は機械的に切る
            if cur_s is not None:
                out.append((cur_s, cur_e))
                cur_s = None
            for k in range(s, e, max_chars):
                out.append((k, min(k + max_chars, e)))
            continue
        if cur_s is None:
            cur_s, cur_e = s, e
        elif e - cur_s <= limit:
            cur_e = e
        else:
            out.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    if cur_s is not None:
        out.append((cur_s, cur_e))
    return out


def _trim_to_sentence(prev: str, limit: int) -> str | None:
    """直前の段落を limit 字以内にする。切るときは文の途中から始めず、文の頭から始める。"""
    prev = prev.strip()
    if len(prev) <= limit:
        return prev or None
    tail = prev[-limit:]
    m = _SENT_RE.search(tail)
    if m and m.end() < len(tail):
        tail = tail[m.end():]
    return tail.strip() or None


def _group(units: list[tuple[int, int, int]], limit: int) -> list[tuple[int, int, int]]:
    """unit を先頭から順に、limit 字を超えない範囲で1つにまとめる。返り値は (start, end, 先頭の段落番号)。"""
    groups: list[tuple[int, int, int]] = []
    for s, e, pi in units:
        if groups and e - groups[-1][0] <= limit:
            gs, _, gpi = groups[-1]
            groups[-1] = (gs, e, gpi)
        else:
            groups.append((s, e, pi))
    return groups


def split(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """本文を Chunk の列に分ける。すべての Chunk をつなぐと本文に戻る。

    分割数は、段落と文の境界で切れる範囲での最小にする。そのうえで、その分割数になる
    いちばん小さい上限で分け直し、長さをなるべく均等にする (上限の字数は超えない)。
    """
    if len(text) <= max_chars:
        return [Chunk(0, text, None)]
    paras = _spans(text, _PARA_RE)
    # 上限を超える段落は文に分ける (文末のない長い文は機械的に切る)
    units: list[tuple[int, int, int]] = []  # (start, end, 段落番号)
    for pi, (s, e) in enumerate(paras):
        if e - s > max_chars:
            units.extend((a, b, pi) for a, b in _split_long(s, e, text, max_chars, 1))
        else:
            units.append((s, e, pi))

    # 貪欲にまとめた個数は上限に対して単調に減るので、最小の個数になる最小の上限を二分探索で求める
    k_min = len(_group(units, max_chars))
    lo, hi = max(e - s for s, e, _ in units), max_chars
    while lo < hi:
        mid = (lo + hi) // 2
        if len(_group(units, mid)) <= k_min:
            hi = mid
        else:
            lo = mid + 1
    groups = _group(units, lo)

    chunks: list[Chunk] = []
    for gs, ge, gpi in groups:
        prev = None
        if gs > 0:
            # 直前の段落: 先頭が段落の途中なら同じ段落の手前、そうでなければ一つ前の段落
            ps, pe = paras[gpi]
            if gs > ps:
                prev = text[ps:gs]
            elif gpi > 0:
                prev = text[paras[gpi - 1][0]:paras[gpi - 1][1]]
            if prev is not None:
                prev = _trim_to_sentence(prev, max_chars // 4)
        chunks.append(Chunk(gs, text[gs:ge], prev))
    return chunks
