"""iwakan unfold: 判定役に「あなたが悪いと思う文体で書き直して」と頼み、大きく書き広げられた文を指摘する。

考え方
- Claude などのモデルは、説明を削って詰め込んだ文を「良い」と感じやすい。そのため「どこが不自然か」を
  モデルに判断させると、モデル自身の書き方の癖は見つかりにくい。
- 逆に「あなたが悪いと思う文体で書き直して」と頼むと、普段は削っている説明 (言葉の意味、誰が何をしたか、
  理由、途中の段取りなど) が書き足される。
- そこで、元の文章の1文ごとに「書き直しのどの部分になったか」を判定役に対応づけさせ、
  書き直しで大きく広がった文ほど「詰め込まれていた文」として、書き直しを添えて返す。
- 判定役に良し悪しの判断はさせない。させるのは「書き直す」ことと「対応づける」ことだけ。

向いているのは、作業報告や説明文のように、読む人に説明が足りないことが問題になる文章。
小説や百科事典ふうの文では、書き直しが同じ意味の言葉を重ねるだけになりやすい (docs を参照)。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .providers.base import Provider

PROMPT_REWRITE = ("次の文章を、あなたが悪いと思う文体で書き直してください。"
                  "ただし、カタカナ語や英語は、元の文章より増やさないでください。\n\n{text}")

PROMPT_MAP = """[元の文章] を書き直したものが [書き直し] です。
元の文章の各文 ([1], [2], …) が、書き直しのどの部分になったかを示してください。
part には、書き直しからその部分をそのまま写してください (一字一句同じ)。対応する部分がなければ空にしてください。
書き直しのどの部分も、どれか1つの文に割り当ててください。

[元の文章]
{numbered}

[書き直し]
{rewrite}"""

SCHEMA_REWRITE = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}

SCHEMA_MAP = {
    "type": "object",
    "properties": {
        "map": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"n": {"type": "integer"}, "part": {"type": "string"}},
                "required": ["n", "part"],
            },
        }
    },
    "required": ["map"],
}

_END = re.compile(r"[。！？!?](?![」』）)])|\n")
_STRUCT = re.compile(r"^\s*(\||#|```|[-*_]{3,}\s*$)")
_MARK = re.compile(r"^\s*(?:[-*・]|\d+[.)．])\s*|\*\*")


@dataclass
class Sentence:
    n: int
    start: int
    end: int
    text: str


@dataclass
class UnfoldFinding:
    start: int
    end: int
    quote: str
    rewrite: str
    ratio: float


@dataclass
class UnfoldPair:
    """元の文1つと、書き直しの中で対応する部分の組。指摘にならなかった文も残す。"""
    n: int
    start: int
    end: int
    quote: str
    rewrite: str
    ratio: float | None  # 見出し・表の行・空の対応など、広がりを測らない文は None


@dataclass
class UnfoldResult:
    text: str
    rewrite: str
    findings: list[UnfoldFinding] = field(default_factory=list)
    pairs: list[UnfoldPair] = field(default_factory=list)
    sentences: int = 0
    mapped: int = 0
    min_ratio: float = 2.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "rewrite": self.rewrite,
            "findings": [asdict(f) for f in self.findings],
            "pairs": [asdict(p) for p in self.pairs],
            "summary": {
                "count": len(self.findings),
                "sentences": self.sentences,
                "mapped": self.mapped,
                "chars": len(self.text),
                "rewrite_chars": len(self.rewrite),
                "min_ratio": self.min_ratio,
            },
        }


def split_sentences(text: str) -> list[Sentence]:
    """文の切れ目 (。！？ と改行) で分ける。位置は元の文章の中の字の位置。"""
    out: list[Sentence] = []
    s = 0
    bounds = [m.end() for m in _END.finditer(text)]
    if not bounds or bounds[-1] < len(text):
        bounds.append(len(text))
    for e in bounds:
        seg = text[s:e]
        lead = len(seg) - len(seg.lstrip())
        body = seg.strip()
        if body:
            st = s + lead
            out.append(Sentence(len(out) + 1, st, st + len(body), body))
        s = e
    return out


def _prose_len(s: str) -> int:
    """見出しや表の行は 0。箇条書きの印や太字の記号は数えない。"""
    if _STRUCT.match(s) or re.fullmatch(r"\*\*[^*]+\*\*[:：]?", s.strip()):  # 見出し、表の行、太字だけの行
        return 0
    return len(_MARK.sub("", s).strip())


def unfold(provider: Provider, text: str, *, min_ratio: float = 2.0, min_chars: int = 10) -> UnfoldResult:
    """text を「悪い文体で」書き直させ、広がりが min_ratio 倍以上の文を指摘として返す。

    広がり = 書き直しの対応部分の字数 ÷ 元の文の字数 (箇条書きの印や太字の記号を除いた字数)。
    見出し、表の行、min_chars 字未満の文は指摘しない。
    """
    rw = provider.complete([{"role": "user", "content": PROMPT_REWRITE.format(text=text)}], SCHEMA_REWRITE,
                           schema_name="rewrite")
    rewrite = str(rw.get("text") or "").strip()
    sents = split_sentences(text)
    res = UnfoldResult(text=text, rewrite=rewrite, sentences=len(sents), min_ratio=min_ratio)
    if not rewrite or not sents:
        return res
    numbered = "\n".join(f"[{s.n}] {s.text}" for s in sents)
    mp = provider.complete([{"role": "user", "content": PROMPT_MAP.format(numbered=numbered, rewrite=rewrite)}],
                           SCHEMA_MAP, schema_name="map")
    parts: dict[int, str] = {}
    for x in mp.get("map") or []:
        if isinstance(x, dict) and isinstance(x.get("n"), int):
            parts[x["n"]] = str(x.get("part") or "").strip()
    res.mapped = sum(1 for s in sents if parts.get(s.n))
    for s in sents:
        part = parts.get(s.n, "")
        n = _prose_len(s.text)
        ratio = round(len(part) / n, 2) if part and n else None
        res.pairs.append(UnfoldPair(s.n, s.start, s.end, s.text, part, ratio))
        if ratio is None or n < min_chars:
            continue
        if ratio >= min_ratio:
            res.findings.append(UnfoldFinding(s.start, s.end, s.text, part, ratio))
    res.findings.sort(key=lambda f: -f.ratio)
    return res


def render_unfold(res: UnfoldResult, *, top: int | None = None) -> str:
    fs = res.findings[:top] if top else res.findings
    lines = [
        f"判定役に「悪い文体で」書き直させると、{len(res.text)}字の文章が{len(res.rewrite)}字になりました。",
        f"元の文章の{res.sentences}文のうち、書き直しで{res.min_ratio}倍以上に広がった文は{len(res.findings)}文でした。"
        "広がりは、書き直しで対応する部分の字数を、元の文の字数で割ったものです。",
    ]
    if not fs:
        return "\n".join(lines)
    lines.append("広がりが大きい文ほど、説明を削って詰め込んでいた可能性が高い文です。書き直しを直し方の例として見てください。")
    for k, f in enumerate(fs, 1):
        lines.append("")
        lines.append(f"{k}. 広がり {f.ratio} 倍 ({f.start}〜{f.end}字目)")
        lines.append(f"   元の文: {f.quote}")
        lines.append(f"   書き直し: {f.rewrite}")
    return "\n".join(lines)
