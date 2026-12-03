"""iwakan: AIが書いた日本語の違和感を、箇所・分類・理由・修正例で返す診断ツール。

    import iwakan
    r = iwakan.check("あなたの帰りが遅かったため、私は少し心配していました。", context="恋人どうしの会話。ため口")
    for f in r.findings:
        print(f.start, f.end, f.category, f.severity, f.reason, f.suggestion)
"""
from __future__ import annotations

__version__ = "0.1.0.dev0"

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

from .cache import Cache, NullCache
from .providers import _http
from .judge import Judge, JudgeError, Panel, compare_with, merge_votes
from .schema import CompareResult, Finding, Result
from .taxonomy import Taxonomy, load_taxonomy


def make_judge(
    model: str | None = None,
    *,
    judges: Sequence[str] | None = None,
    base_url: str | None = None,
    taxonomy=None,
    cache: bool = True,
    min_votes: int | None = None,
    prompt_version: str | None = None,
    max_chars: int | None = None,
    api_key_env: str | None = None,
    concurrency: int | None = None,
    triage_model: str | None = None,
    triage_audit: float = 0.0,
):
    """model か judges (複数) から、Judge か Panel を作る。

    triage_model を指定すると 2段階で判定する: 先に軽いモデルで判定し、指摘がなかったチャンクは本命のモデルに送らない
    (指摘の見落としが増えることがある)。triage_audit は、指摘なしのチャンクを抜き取りで本命にも送る割合 (0〜1)。

    concurrency は、1つのジャッジがプロバイダへ同時に送る数の上限 (長文のチャンクとバッチの行を合わせた数。既定 4)。
    """
    tax = taxonomy if isinstance(taxonomy, Taxonomy) else load_taxonomy(taxonomy)
    shared_cache = Cache() if cache else NullCache()
    opts: dict = {}
    if prompt_version:
        opts["prompt_version"] = prompt_version
    if max_chars:
        opts["max_chars"] = max_chars
    if api_key_env:
        opts["api_key_env"] = api_key_env
    if concurrency:
        opts["max_concurrency"] = concurrency
    if triage_model:
        # 多数決でも軽いモデルは1つを共有する (キャッシュも共有するので、同じチャンクは1回だけ送る)
        opts["triage"] = Judge(triage_model, taxonomy=tax, cache=shared_cache,
                               **{k: v for k, v in opts.items() if k != "max_chars"})
        opts["triage_audit"] = triage_audit
    if judges:
        return Panel(
            [Judge(m, base_url=base_url, taxonomy=tax, cache=shared_cache, **opts) for m in judges], min_votes=min_votes
        )
    return Judge(model, base_url=base_url, taxonomy=tax, cache=shared_cache, **opts)


def _release(j) -> None:
    """関数の中で作ったジャッジのスレッドとキャッシュの接続を閉じる (渡された judge は閉じない)。"""
    j.close()
    members = getattr(j, "judges", [j])
    for t in {id(x.triage): x.triage for x in members if getattr(x, "triage", None) is not None}.values():
        t.close()
        members = [*members, t]
    caches = {id(x.cache): x.cache for x in members}
    for c in caches.values():
        c.close()
    _http.close_idle()  # 取っておいた接続も閉じる


def check(
    text: str,
    context: str | None = None,
    *,
    model: str | None = None,
    judges: Sequence[str] | None = None,
    base_url: str | None = None,
    taxonomy=None,
    cache: bool = True,
    min_votes: int | None = None,
    judge=None,
    **kw,
) -> Result:
    """1つの文を診断する。kw: only / skip / use / source_model。"""
    j = judge or make_judge(model, judges=judges, base_url=base_url, taxonomy=taxonomy, cache=cache, min_votes=min_votes)
    try:
        return j.check(text, context, **kw)
    finally:
        if judge is None:
            _release(j)


def check_many(
    texts: Sequence[str],
    contexts: Sequence[str | None] | None = None,
    *,
    concurrency: int = 4,
    model: str | None = None,
    judges: Sequence[str] | None = None,
    base_url: str | None = None,
    taxonomy=None,
    cache: bool = True,
    min_votes: int | None = None,
    judge=None,
    **kw,
) -> list[Result]:
    """複数の文を並列に診断する。結果は入力と同じ順。

    judge を渡したときは、プロバイダへの同時呼び出しはその judge の上限 (既定 4) までになる。
    """
    contexts = list(contexts) if contexts is not None else [None] * len(texts)
    if len(contexts) != len(texts):
        raise ValueError("texts と contexts の長さが違います")
    j = judge or make_judge(
        model, judges=judges, base_url=base_url, taxonomy=taxonomy, cache=cache, min_votes=min_votes,
        concurrency=concurrency,
    )
    try:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            return list(ex.map(lambda tc: j.check(tc[0], tc[1], **kw), zip(texts, contexts)))
    finally:
        if judge is None:
            _release(j)


def compare(
    text_a: str,
    text_b: str,
    context: str | None = None,
    *,
    model: str | None = None,
    judges: Sequence[str] | None = None,
    base_url: str | None = None,
    taxonomy=None,
    cache: bool = True,
    min_votes: int | None = None,
    judge=None,
    **kw,
) -> CompareResult:
    """2つの文を比べる。主な結果は density_winner (単独診断の密度が低い方)。
    winner は 2通りの順の答えが一致したときだけ "a" / "b"、割れたら "tie"。"""
    j = judge or make_judge(model, judges=judges, base_url=base_url, taxonomy=taxonomy, cache=cache, min_votes=min_votes)
    try:
        return compare_with(j, text_a, text_b, context, **kw)
    finally:
        if judge is None:
            _release(j)


__all__ = [
    "__version__",
    "check",
    "check_many",
    "compare",
    "make_judge",
    "Judge",
    "Panel",
    "JudgeError",
    "Result",
    "Finding",
    "CompareResult",
    "Taxonomy",
    "load_taxonomy",
    "merge_votes",
]
