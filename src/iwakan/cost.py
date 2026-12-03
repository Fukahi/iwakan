"""費用の見積もり。

トークン数は文字数からの概算 (日本語は1文字あたり約1.25トークン、英数字は約0.3トークン)。
金額は単価がないと出せない。単価 (USD / 100万トークン) は --price-in / --price-out か、
環境変数 IWAKAN_PRICE_IN / IWAKAN_PRICE_OUT で渡す。iwakan は単価表を持たない。
キャッシュ済みの呼び出しも数えるので、見積もりは上限側に寄る。
思考レベル付きのモデル (例: gemini-4-neon-medium) は、出力に思考トークンの目安を足す。
思考トークンの量は文や設定で大きく変わり、公開された基準もないため、THINKING_TOKENS は粗い目安。
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

from .chunk import DEFAULT_MAX_CHARS, split
from .prompt import DEFAULT_PROMPT_VERSION, build_messages, build_preference_messages
from .taxonomy import Taxonomy, load_taxonomy

OUTPUT_TOKENS_PER_CALL = 300
PREFERENCE_OUTPUT_TOKENS = 20
# 思考レベルごとの、1回あたりの思考トークンの目安 (多めに見積もる側に置く)
THINKING_TOKENS = {"minimal": 0, "low": 1000, "medium": 3000, "high": 6000, "xhigh": 12000}


def thinking_tokens_for(models) -> int:
    """モデル指定の列から、1回あたりの思考トークンの目安 (いちばん多いもの) を返す。None は標準の判定役。"""
    from .providers import DEFAULT_JUDGE
    from .providers.gemini import split_thinking_level

    best = 0
    for m in models:
        name = (m or DEFAULT_JUDGE).split(":", 1)[-1]
        _, level = split_thinking_level(name)
        best = max(best, THINKING_TOKENS.get(level or "", 0))
    return best


def estimate_tokens(text: str) -> int:
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    other = len(text) - ascii_chars
    return int(round(other * 1.25 + ascii_chars * 0.3))


@dataclass
class Estimate:
    texts: int
    calls: int
    input_tokens: int
    output_tokens: int
    fixed_tokens_per_call: int
    price_in: float | None = None  # USD / 100万トークン
    thinking_tokens_per_call: int = 0
    price_out: float | None = None

    @property
    def cost_usd(self) -> float | None:
        if self.price_in is None or self.price_out is None:
            return None
        return round(self.input_tokens / 1e6 * self.price_in + self.output_tokens / 1e6 * self.price_out, 4)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cost_usd"] = self.cost_usd
        return d


def prices_from_env() -> tuple[float | None, float | None]:
    def f(name: str) -> float | None:
        v = os.environ.get(name)
        return float(v) if v else None

    return f("IWAKAN_PRICE_IN"), f("IWAKAN_PRICE_OUT")


def estimate(
    texts: list[str],
    contexts: list[str | None] | None = None,
    *,
    taxonomy: Taxonomy | None = None,
    judges: int = 1,
    compare: bool = False,
    only=None,
    skip=None,
    use: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    price_in: float | None = None,
    price_out: float | None = None,
    thinking_tokens: int = 0,
) -> Estimate:
    """texts を診断したときのトークン数と費用の目安。compare=True なら texts は [A, B] の組の平坦な列。"""
    tax = taxonomy or load_taxonomy()
    contexts = contexts or [None] * len(texts)
    calls = in_tok = out_tok = 0
    fixed = 0
    for text, ctx in zip(texts, contexts):
        active, _ = tax.active(only=only, skip=skip, use=use, has_context=bool(ctx))
        if not active or not text.strip():
            continue
        for ch in split(text, max_chars):
            msgs, _ = build_messages(tax, active, ch.text, ctx, prev_paragraph=ch.prev_paragraph, version=prompt_version)
            total = sum(estimate_tokens(m["content"]) for m in msgs)
            body = estimate_tokens(msgs[-1]["content"])
            fixed = max(fixed, total - body)
            calls += 1
            in_tok += total
            out_tok += OUTPUT_TOKENS_PER_CALL + thinking_tokens
    if compare:
        for i in range(0, len(texts) - 1, 2):
            msgs, _ = build_preference_messages(texts[i], texts[i + 1], contexts[i])
            t = sum(estimate_tokens(m["content"]) for m in msgs)
            calls += 2
            in_tok += 2 * t
            out_tok += 2 * (PREFERENCE_OUTPUT_TOKENS + thinking_tokens)
    if price_in is None and price_out is None:
        price_in, price_out = prices_from_env()
    return Estimate(
        texts=len(texts),
        calls=calls * judges,
        input_tokens=in_tok * judges,
        output_tokens=out_tok * judges,
        fixed_tokens_per_call=fixed,
        price_in=price_in,
        price_out=price_out,
        thinking_tokens_per_call=thinking_tokens,
    )
