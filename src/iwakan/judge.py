"""ジャッジ本体: 分割 → プロンプト → プロバイダ → 引用の位置特定 → 結果。複数ジャッジの多数決もここ。"""
from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Iterable, Sequence

from . import __version__
from .cache import Cache, NullCache, make_key
from .chunk import DEFAULT_MAX_CHARS, split
from .locate import Locator
from .prompt import DEFAULT_PROMPT_VERSION, build_messages, build_preference_messages
from .providers import Provider, ProviderError, family_of, make_provider
from .providers.base import USAGE_KEYS, start_usage, take_usage
from .schema import CompareResult, Finding, Result
from .taxonomy import Taxonomy, load_taxonomy

LENGTH_RATIO_WARN = 1.5
DEFAULT_MAX_CONCURRENCY = 4


class JudgeError(Exception):
    pass


def _taxonomy_fingerprint(active) -> str:
    blob = json.dumps(
        [[c.id, c.name, c.definition, list(c.examples)] for c in active], ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _has_findings(raw) -> bool:
    items = raw.get("findings") if isinstance(raw, dict) else None
    return isinstance(items, list) and all(isinstance(it, dict) for it in items)


def _complete_findings(raw) -> bool:
    """キャッシュしてよい応答か。どの指摘にも引用 (空でない文字列) があること。

    引用のない要素 (空の {} など) は使えないので読み飛ばすが、その応答はキャッシュせず、再実行で尋ね直す。
    """
    return _has_findings(raw) and all(
        isinstance(it.get("quote"), str) and it["quote"].strip() for it in raw["findings"]
    )


_PREFER_ANSWERS = ("first", "second", "tie")


def _prefer_answer(raw) -> str | None:
    ans = raw.get("more_natural") if isinstance(raw, dict) else None
    ans = ans.strip().lower() if isinstance(ans, str) else None
    return ans if ans in _PREFER_ANSWERS else None


def _clean(raw: dict, allowed: set[str]) -> list[dict]:
    """ジャッジの返り値を検査し、使える指摘だけを返す。"""
    if not _has_findings(raw):  # 形式が壊れた応答を「指摘なし」として扱わない
        raise JudgeError(f"findings の形式が正しくありません: {str(raw)[:200]}")
    items = raw["findings"]
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cat = str(it.get("category", "")).strip().upper()
        quote = it.get("quote")
        if cat not in allowed or not isinstance(quote, str) or not quote.strip():
            continue
        try:
            sev = int(it.get("severity", 1))
        except (TypeError, ValueError):
            sev = 1
        conf = it.get("confidence")
        try:
            conf = None if conf is None else max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            conf = None
        out.append(
            {
                "quote": quote,
                "category": cat,
                "severity": max(1, min(3, sev)),
                "reason": str(it.get("reason", "")),
                "suggestion": str(it.get("suggestion", "") or ""),
                "confidence": conf,
            }
        )
    return out


class Judge:
    """1つのモデルによるジャッジ。

    >>> judge = Judge(model="openai:gpt-4.1-mini")
    >>> r = judge.check("指摘を直して、dev に出し直しました。")
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        provider: Provider | None = None,
        taxonomy: Taxonomy | str | Path | None = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        cache: bool | Cache | NullCache = True,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        triage: "Judge | None" = None,
        triage_audit: float = 0.0,
    ):
        # 2段階の判定 (既定はなし): triage の軽いモデルが何も指摘しなかったチャンクは、このジャッジに送らない
        self.triage = triage
        self.triage_audit = max(0.0, min(1.0, float(triage_audit)))
        self.provider = provider or make_provider(model, base_url=base_url, api_key=api_key, api_key_env=api_key_env)
        self.taxonomy = taxonomy if isinstance(taxonomy, Taxonomy) else load_taxonomy(taxonomy)
        self.prompt_version = prompt_version
        if cache is True:
            self.cache = Cache()
        elif cache is False or cache is None:
            self.cache = NullCache()
        else:
            self.cache = cache
        self.max_chars = max_chars
        # 同じキーの呼び出しが並列で重なったとき、1回だけ送る (singleflight)
        self._inflight: dict[str, threading.Lock] = {}
        self._inflight_guard = threading.Lock()
        # このジャッジからプロバイダへ同時に送る数の上限。チャンクの並列化とバッチの並列化が重なっても、これを超えない
        limit = max(1, int(max_concurrency))
        cap = getattr(self.provider, "max_concurrency", None)
        if cap:
            limit = min(limit, max(1, int(cap)))
        self.max_concurrency = limit
        self._slots = threading.BoundedSemaphore(limit)
        # 長文のチャンク用のスレッドプール。ジャッジごとに1つを共有し、行ごとに作らない (スレッド数を上限の分に抑える)
        self._pool: ThreadPoolExecutor | None = None
        self._pool_guard = threading.Lock()

    def _chunk_pool(self) -> ThreadPoolExecutor:
        with self._pool_guard:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self.max_concurrency, thread_name_prefix="iwakan-chunk")
            return self._pool

    def _triage(self, messages, schema, key_parts: dict, text: str) -> dict:
        """軽いモデルで先に判定し、このジャッジに送るか (escalated) を決める。

        送る: 軽いモデルが1件でも指摘した (確信度・分類・引用が見つかるかは問わない)、軽いモデルの呼び出しが失敗した、
        抜き取り (triage_audit の割合。本文のハッシュで決まるので、同じ本文なら毎回同じ) に当たった。
        """
        info = {"escalated": True, "cached": True, "usage": None, "error": False, "audited": False}
        try:
            raw, info["cached"], info["usage"] = self.triage._call(
                messages, schema, key_parts, "report_findings", valid=_complete_findings
            )
            flagged = not _has_findings(raw) or bool(raw["findings"])
        except JudgeError:
            info["error"] = True
            return info
        if flagged:
            return info
        if self.triage_audit and int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) < self.triage_audit * 2**32:
            info["audited"] = True
            return info
        info["escalated"] = False
        return info

    def close(self) -> None:
        """チャンク用のスレッドプールを閉じる。閉じたあとも check は使える (必要になればプールを作り直す)。"""
        with self._pool_guard:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True)

    @property
    def label(self) -> str:
        return self.provider.label

    def _call(self, messages, schema, key_parts: dict, schema_name: str, valid=None) -> tuple[dict, bool, dict | None]:
        """(応答, キャッシュから返したか, 使ったトークン数) を返す。キャッシュから返したときトークン数は None。

        valid に合わない応答はキャッシュに書かず、キャッシュにあっても使わない (再実行で直るように)。"""
        valid = valid or (lambda raw: isinstance(raw, dict))
        # 送る内容そのもの (分類表の重さの説明や例示も含む) をキーに入れる。分類表の版が同じでも中身が違えば別のキーになる
        sent = hashlib.sha256(
            json.dumps({"messages": messages, "schema": schema}, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        key = make_key(
            provider=self.provider.name,
            model=self.provider.model,
            params=self.provider.params,
            prompt_version=self.prompt_version,
            taxonomy_version=self.taxonomy.version,
            sent=sent,
            **key_parts,
        )
        hit = self.cache.get(key)
        if hit is not None and valid(hit):
            return hit, True, None
        with self._inflight_guard:
            lock = self._inflight.setdefault(key, threading.Lock())
        try:
            with lock:
                hit = self.cache.get(key)  # 先に走った呼び出しの結果を待って使う
                if hit is not None and valid(hit):
                    return hit, True, None
                start_usage()  # 同じスレッドで送ったリクエストの usage を数える
                try:
                    with self._slots:
                        out = self.provider.complete(messages, schema, schema_name=schema_name)
                except ProviderError as e:
                    raise JudgeError(str(e)) from e
                except OSError as e:  # 想定外の入出力エラーも、その文だけのエラーにする
                    raise JudgeError(f"{self.label}: {e}") from e
                finally:
                    usage = take_usage()
                if valid(out):
                    self.cache.set(key, out)
                return out, False, usage
        finally:
            with self._inflight_guard:
                if self._inflight.get(key) is lock:
                    del self._inflight[key]

    def check(
        self,
        text: str,
        context: str | None = None,
        *,
        only: Iterable[str] | None = None,
        skip: Iterable[str] | None = None,
        use: str | None = None,
        source_model: str | None = None,
    ) -> Result:
        context = context.strip() if context and context.strip() else None
        active, skipped = self.taxonomy.active(only=only, skip=skip, use=use, has_context=context is not None)
        meta = self._base_meta(skipped, use)
        warnings = _family_warnings(source_model, [self.provider])
        if warnings:
            meta["warnings"] = warnings
        if not active or not text.strip():
            meta.update({"cached": False, "dropped_findings": 0, "prev_paragraph_quotes": 0, "chunks": 0,
                         "usage": _empty_usage()})
            return Result(text, context, [], meta)

        allowed = {c.id for c in active}
        fp = _taxonomy_fingerprint(active)
        findings: list[Finding] = []
        # 使った位置は分類ごとに持つ。同じ語句が2回出るとき、同じ分類の2つ目の指摘は2回目の出現に当てる。
        # 別の分類の指摘は、同じ箇所への指摘として最初の出現から当てる。
        used: dict[str, set[tuple[int, int]]] = {}
        dropped = 0
        from_prev = 0
        located_by = {"exact": 0, "nfkc": 0, "folded": 0}
        all_cached = True
        chunks = split(text, self.max_chars)

        def ask(ch):
            messages, schema = build_messages(
                self.taxonomy, active, ch.text, context, prev_paragraph=ch.prev_paragraph, version=self.prompt_version
            )
            key_parts = {"kind": "check", "text": ch.text, "prev": ch.prev_paragraph, "context": context, "categories": fp}
            tinfo = None
            if self.triage is not None:
                tinfo = self._triage(messages, schema, key_parts, ch.text)
                if not tinfo["escalated"]:
                    return {"findings": []}, tinfo["cached"], None, tinfo
            raw, cached, used_tokens = self._call(messages, schema, key_parts, "report_findings", valid=_complete_findings)
            return raw, cached, used_tokens, tinfo

        # 呼び出しはチャンクごとに並列で送り、引用の位置特定は本文の順に1つずつ行う (結果は直列と同じになる)
        if self.max_concurrency <= 1 or len(chunks) <= 1:
            answers = [ask(ch) for ch in chunks]
        else:
            answers = _map_ordered(ask, chunks, self._chunk_pool())
        usage = _empty_usage()
        triage = None
        if self.triage is not None:
            triage = {"model": self.triage.label, "chunks": len(chunks), "escalated": 0, "skipped": 0, "errors": 0,
                      "audited": 0, "audit_missed": 0, "usage": _empty_usage()}
        for ch, (raw, cached, used_tokens, tinfo) in zip(chunks, answers):
            all_cached = all_cached and cached
            if tinfo is not None:
                all_cached = all_cached and tinfo["cached"]
                _add_usage(triage["usage"], tinfo["cached"], tinfo["usage"])
                _add_usage(usage, tinfo["cached"], tinfo["usage"])
                triage["escalated" if tinfo["escalated"] else "skipped"] += 1
                triage["errors"] += tinfo["error"]
                triage["audited"] += tinfo["audited"]
                if tinfo["audited"] and _has_findings(raw) and raw["findings"]:
                    triage["audit_missed"] += 1  # 軽いモデルは指摘なしとしたが、このジャッジは指摘した
                if not tinfo["escalated"]:
                    continue
            _add_usage(usage, cached, used_tokens)
            items = _clean(raw, allowed)
            loc = Locator(ch.text)
            # 引用のない要素は位置を特定できないので、読み飛ばした指摘として数える
            dropped += sum(1 for it in raw["findings"] if not (isinstance(it.get("quote"), str) and it["quote"].strip()))
            for it in items:
                cat_used = used.setdefault(it["category"], set())
                local_used = {(s - ch.start, e - ch.start) for s, e in cat_used if ch.start <= s < ch.end}
                found = loc.find(it["quote"], local_used)
                if found is None and _unescape_quote(it["quote"]) != it["quote"]:
                    found = loc.find(_unescape_quote(it["quote"]), local_used)
                if found is None:
                    if ch.prev_paragraph and Locator(ch.prev_paragraph).find(it["quote"]) is not None:
                        from_prev += 1  # 本文ではなく、参考に渡した直前の段落からの引用 (捨てた指摘とは別に数える)
                    else:
                        dropped += 1
                    continue
                pos, stage = found
                located_by[stage] += 1
                s, e = pos[0] + ch.start, pos[1] + ch.start
                if (s, e) in cat_used:
                    continue  # 同じ箇所・同じ分類の重複
                cat_used.add((s, e))
                findings.append(
                    Finding(
                        start=s,
                        end=e,
                        quote=text[s:e],
                        category=it["category"],
                        severity=it["severity"],
                        reason=it["reason"],
                        suggestion=it["suggestion"],
                        confidence=it["confidence"],
                        votes=None,
                    )
                )
        findings.sort(key=lambda f: (f.start, f.end, f.category))
        meta.update({"cached": all_cached, "dropped_findings": dropped, "prev_paragraph_quotes": from_prev,
                     "located_by": located_by, "chunks": len(chunks), "usage": usage})
        if triage is not None:
            meta["triage"] = triage
        self._param_meta(meta)
        return Result(text, context, findings, meta)

    def prefer(self, first: str, second: str, context: str | None = None) -> str:
        """1通りの順で「どちらが自然か」を尋ねる。返り値は "first" / "second" / "tie"。"""
        messages, schema = build_preference_messages(first, second, context)
        raw, _, _ = self._call(
            messages, schema, {"kind": "prefer", "first": first, "second": second, "context": context}, "report_preference",
            valid=lambda r: _prefer_answer(r) is not None,
        )
        ans = _prefer_answer(raw)
        if ans is None:  # 壊れた応答を引き分けとして扱わない
            raise JudgeError(f"more_natural の形式が正しくありません: {str(raw)[:200]}")
        return ans

    def compare(self, a: str, b: str, context: str | None = None, **kw) -> CompareResult:
        return compare_with(self, a, b, context, **kw)

    def _base_meta(self, skipped: dict, use: str | None) -> dict:
        meta: dict = {
            "judge": self.label,
            "taxonomy_version": self.taxonomy.version,
            "prompt_version": self.prompt_version,
            "iwakan_version": __version__,
        }
        self._param_meta(meta)
        if use:
            meta["use"] = use
        if skipped:
            meta["skipped_categories"] = skipped
        no_ctx = [k for k, v in skipped.items() if v == "no_context"]
        if no_ctx:
            meta["notes"] = [f"{', '.join(no_ctx)} は context がないため判定していません"]
        return meta


    def _param_meta(self, meta: dict) -> None:
        """実際に送った生成パラメータを meta に書く (seed を外して送り直したときは seed を載せない)。"""
        p = self.provider.effective_params
        meta["temperature"] = p.get("temperature")
        for k in ("seed", "thinking_level"):
            if k in p:
                meta[k] = p[k]
            else:
                meta.pop(k, None)


def _map_ordered(fn, items, pool: ThreadPoolExecutor) -> list:
    """items に fn を pool で並列に当て、items と同じ順の結果を返す。

    すべての呼び出しが終わるのを待ってから、items の順で最初の例外を送出する
    (成功した分はキャッシュに入るので、再実行したときに送り直さない)。
    fn は pool に別の仕事を投げないこと (同じ pool の中で待つと詰まる)。
    """
    futures = [pool.submit(fn, it) for it in items]
    wait(futures)
    return [f.result() for f in futures]


def _unescape_quote(q: str) -> str:
    """プロンプトでは本文中の閉じタグ </本文> を <\\/本文> にして送る。それをそのまま引用されたら元に戻す。"""
    return q.replace("<\\/", "</")


def _family_warnings(source_model: str | None, providers: Sequence[Provider]) -> list[str]:
    if not source_model:
        return []
    src = family_of(source_model)
    if src == "unknown":
        return []
    same = [p.label for p in providers if p.family == src]
    if not same:
        return []
    return [
        f"診断対象の生成元 ({source_model}) とジャッジ ({', '.join(same)}) が同じ系列 ({src}) です。"
        "自分の系列の出力を甘く評価する偏りがあり得ます。--judges で系列の違うモデルを併用してください。"
    ]


MERGE_MIN_OVERLAP = 0.5


def _overlap_ratio(a: Finding, b: Finding) -> float:
    """重なった文字数を、短い方の長さで割った値 (0〜1)。"""
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    return inter / max(1, min(a.end - a.start, b.end - b.start))


def _group_findings(results: Sequence[Result]) -> list[list[tuple[Finding, int]]]:
    """同じ箇所への指摘を (指摘, ジャッジの番号) のグループにまとめる。"""
    items: list[tuple[Finding, int]] = [(f, i) for i, r in enumerate(results) for f in r.findings]
    items.sort(key=lambda t: (t[0].start, -(t[0].end - t[0].start), t[1]))
    groups: list[list[tuple[Finding, int]]] = []
    # まだ指摘を受け入れうるグループ (作った順)。指摘は開始位置の順に来るので、
    # メンバーのどれかが f.start までに終わっているグループには、もう誰も入れない
    active: list[tuple[list[tuple[Finding, int]], list[int]]] = []  # (グループ, [最小の end])
    for f, ji in items:
        active = [(g, m) for g, m in active if m[0] > f.start]
        best, best_score = None, 0.0
        for g, m in active:
            ratios = [_overlap_ratio(f, gf) for gf, _ in g]
            if min(ratios) >= MERGE_MIN_OVERLAP and sum(ratios) / len(ratios) > best_score:
                best, best_score = (g, m), sum(ratios) / len(ratios)
        if best is None:
            g = [(f, ji)]
            groups.append(g)
            active.append((g, [f.end]))
        else:
            best[0].append((f, ji))
            best[1][0] = min(best[1][0], f.end)
    return groups


def merge_votes(results: Sequence[Result], labels: Sequence[str], min_votes: int | None = None) -> list[Finding]:
    """複数ジャッジの指摘を、同じ箇所への指摘ごとにまとめる。min_votes 以上のジャッジが指摘した箇所だけを残す。

    まとめ方: 指摘を位置順に見て、グループの全員と「短い方の半分以上」重なるときだけ、そのグループに入れる。
    A と B、B と C が少しずつ重なるだけの A と C が、つながって1つになることはない。
    票はジャッジの番号で数える。同じモデルを2つ並べても2票になる。
    """
    n = len(results)
    if min_votes is None:
        min_votes = n // 2 + 1
    clusters = {k: g for k, g in enumerate(_group_findings(results))}

    merged: list[Finding] = []
    for members in clusters.values():
        voter_ids = sorted({ji for _, ji in members})
        if len(voter_ids) < min_votes:
            continue
        voters = [labels[ji] for ji in voter_ids]
        # 分類は多数決。同数なら重さの大きい方
        counts: dict[str, set] = {}
        for f, ji in members:
            counts.setdefault(f.category, set()).add(ji)
        cat = max(counts, key=lambda c: (len(counts[c]), max(f.severity for f, _ in members if f.category == c)))
        cands = [f for f, _ in members if f.category == cat]
        rep = max(cands, key=lambda f: (f.confidence or 0, -(f.end - f.start)))
        sevs = sorted(f.severity for f, _ in members)
        merged.append(
            Finding(
                start=rep.start,
                end=rep.end,
                quote=rep.quote,
                category=cat,
                severity=sevs[len(sevs) // 2],
                reason=rep.reason,
                suggestion=rep.suggestion,
                confidence=round(len(voter_ids) / n, 3),
                votes=voters,
            )
        )
    merged.sort(key=lambda f: (f.start, f.end, f.category))
    return merged


def _empty_usage() -> dict:
    return {"calls": 0, "cached_calls": 0, "requests": 0, **{k: 0 for k in USAGE_KEYS}}


def _add_usage(total: dict, cached: bool, used: dict | None) -> None:
    total["calls"] += 1
    if cached:
        total["cached_calls"] += 1
    for k, v in (used or {}).items():
        if k in total and k not in ("calls", "cached_calls"):
            total[k] += v


def _sum_usage(parts) -> dict:
    total = _empty_usage()
    for u in parts:
        for k, v in (u or {}).items():
            if k in total:
                total[k] += v
    return total


def _sum_triage(parts: list[dict]) -> dict:
    """多数決のときの 2段階判定の集計。軽いモデルの呼び出しはジャッジ間で同じキャッシュを使う。"""
    out = dict(parts[0])
    for k in ("escalated", "skipped", "errors", "audited", "audit_missed"):
        out[k] = sum(p[k] for p in parts)
    out["usage"] = _sum_usage(p["usage"] for p in parts)
    return out


class Panel:
    """複数ジャッジの多数決 (--judges a,b,c)。"""

    def __init__(self, judges: Sequence[Judge], min_votes: int | None = None):
        if not judges:
            raise ValueError("ジャッジが1つもありません")
        self.judges = list(judges)
        self.min_votes = min_votes

    @property
    def label(self) -> str:
        return ",".join(j.label for j in self.judges)

    def close(self) -> None:
        for j in self.judges:
            j.close()

    @property
    def taxonomy(self) -> Taxonomy:
        return self.judges[0].taxonomy

    def check(self, text: str, context: str | None = None, *, source_model: str | None = None, **kw) -> Result:
        if len(self.judges) == 1:
            return self.judges[0].check(text, context, source_model=source_model, **kw)
        with ThreadPoolExecutor(max_workers=len(self.judges)) as ex:
            results = list(ex.map(lambda j: j.check(text, context, **kw), self.judges))
        labels = [j.label for j in self.judges]
        findings = merge_votes(results, labels, self.min_votes)
        meta = dict(results[0].meta)
        meta.update(
            {
                "judge": labels,
                "min_votes": self.min_votes or len(labels) // 2 + 1,
                "cached": all(r.meta.get("cached") for r in results),
                "dropped_findings": sum(r.meta.get("dropped_findings", 0) for r in results),
                "prev_paragraph_quotes": sum(r.meta.get("prev_paragraph_quotes", 0) for r in results),
                "located_by": {k: sum(r.meta.get("located_by", {}).get(k, 0) for r in results)
                               for k in ("exact", "nfkc", "folded")},
                "usage": _sum_usage(r.meta.get("usage") for r in results),
                **({"triage": _sum_triage([r.meta["triage"] for r in results])} if "triage" in results[0].meta else {}),
                "per_judge_count": {lab: len(r.findings) for lab, r in zip(labels, results)},
            }
        )
        warnings = _family_warnings(source_model, [j.provider for j in self.judges])
        if warnings:
            meta["warnings"] = warnings
        else:
            meta.pop("warnings", None)
        return Result(results[0].text, results[0].context, findings, meta)

    def prefer(self, first: str, second: str, context: str | None = None) -> str:
        with ThreadPoolExecutor(max_workers=len(self.judges)) as ex:
            votes = list(ex.map(lambda j: j.prefer(first, second, context), self.judges))
        for v in ("first", "second"):
            if votes.count(v) > len(votes) / 2:
                return v
        return "tie"

    def compare(self, a: str, b: str, context: str | None = None, **kw) -> CompareResult:
        return compare_with(self, a, b, context, **kw)


def compare_with(judge, a: str, b: str, context: str | None = None, **kw) -> CompareResult:
    """A・B をそれぞれ単独で診断し、さらに A→B・B→A の2通りの順で自然さを尋ねる (4回の呼び出しは並列)。

    主な結果は単独診断の密度 (1000字あたりの指摘数) で、density_winner は密度の低い方。
    winner は2通りの順の答えが一致したときだけ勝ちとし、割れたら tie にする。
    """
    with ThreadPoolExecutor(max_workers=4) as ex:
        fa = ex.submit(judge.check, a, context, **kw)
        fb = ex.submit(judge.check, b, context, **kw)
        f1 = ex.submit(judge.prefer, a, b, context)  # 文章1 = A
        f2 = ex.submit(judge.prefer, b, a, context)  # 文章1 = B
        ra, rb, first, second = fa.result(), fb.result(), f1.result(), f2.result()
    v1 = {"first": "a", "second": "b"}.get(first, "tie")
    v2 = {"first": "b", "second": "a"}.get(second, "tie")
    winner = v1 if v1 == v2 and v1 != "tie" else "tie"
    da, db = ra.density_per_1k, rb.density_per_1k
    density_winner = "a" if da < db else "b" if db < da else "tie"
    la, lb = max(len(a), 1), max(len(b), 1)
    ratio = round(max(la, lb) / min(la, lb), 3)
    warnings = []
    if ratio > LENGTH_RATIO_WARN:
        warnings.append(f"A と B の長さの比が {ratio} です。長さの違いが判定に影響している可能性があります。")
    if winner != "tie" and density_winner != "tie" and winner != density_winner:
        warnings.append("密度で自然な方と、2つを並べて尋ねた答えが食い違っています。")
    return CompareResult(ra, rb, winner, ratio, [v1, v2], warnings, density_winner=density_winner)
