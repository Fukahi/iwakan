"""コマンドライン: iwakan check / compare / estimate / taxonomy"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from . import __version__, _release, make_judge
from .chunk import DEFAULT_MAX_CHARS
from .cost import estimate, thinking_tokens_for
from .judge import JudgeError, compare_with
from .providers import ProviderError
from .schema import Result
from .taxonomy import load_taxonomy

EXIT_FOUND = 1  # --fail-on に当たった
EXIT_ERROR = 2


# ---------- 入力 ----------

def _is_file(arg: str) -> bool:
    """arg が既存のファイルか。長すぎる文字列や NUL を含む文字列はファイル名として扱わない。"""
    if not arg or len(arg) >= 4096 or "\n" in arg:
        return False
    try:
        return Path(arg).is_file()
    except (OSError, ValueError):  # ENAMETOOLONG (名前が255バイト超) など。Python とファイルシステムで挙動が違う
        return False


def _read_input(arg: str, *, literal: bool = False) -> tuple[str, str]:
    """("text" | "jsonl", 中身) を返す。"-" は標準入力、存在するパスはファイル、それ以外は文字列そのもの。

    literal=True (--text) なら、ファイルかどうかを確かめずに文字列そのものとして扱う。
    """
    if literal:
        return "text", arg
    if arg == "-":
        return "text", sys.stdin.read()
    if _is_file(arg):
        p = Path(arg)
        kind = "jsonl" if p.suffix.lower() == ".jsonl" else "text"
        return kind, p.read_text(encoding="utf-8")
    return "text", arg


def _same_path(out: str | None, path) -> bool:
    if not out or not os.path.exists(out):
        return False
    try:
        return os.path.samefile(out, path)
    except OSError:
        return False


def _is_rules_output(path) -> bool:
    """iwakan rules --format json の出力か。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and isinstance(data.get("rules"), list) and "skipped_rows" in data


def _refuse_same_file(out: str | None, inputs) -> None:
    """--out が入力と同じファイル (別名やリンクを含む) なら止める。書き込みで入力が消えるため。"""
    if not out or not os.path.exists(out):
        return
    for src in inputs:
        if not src or src == "-" or not _is_file(src):
            continue
        try:
            same = os.path.samefile(out, src)
        except OSError:
            same = False
        if same:
            raise ValueError(f"--out に入力と同じファイル ({out}) は指定できません。入力が上書きされて消えます。")


def _jsonl_rows(content: str) -> list[dict]:
    rows = []
    for n, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"JSONL の {n} 行目が読めません: {e}")
    return rows


def _split_ids(s: str | None) -> list[str] | None:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


# ---------- 表示 ----------

def _use_color(stream) -> bool:
    return stream.isatty() and os.environ.get("NO_COLOR") is None and os.environ.get("TERM") != "dumb"


def render(result: Result, taxonomy, *, color: bool = False) -> str:
    text = result.text
    fs = result.findings
    opens: dict[int, list[int]] = {}
    closes: dict[int, list[int]] = {}
    for i, f in enumerate(fs, 1):
        opens.setdefault(f.start, []).append(i)
        closes.setdefault(f.end, []).append(i)
    U, R, DIM, BOLD = ("\033[4;33m", "\033[0m", "\033[2m", "\033[1m") if color else ("", "", "", "")
    out: list[str] = []
    depth = 0
    for pos in range(len(text) + 1):
        for i in closes.get(pos, []):
            depth -= 1
            out.append((R + (U if depth else "") + DIM + f"[{i}]" + R + (U if depth else "")) if color else f"】[{i}]")
        if pos == len(text):
            break
        for _ in opens.get(pos, []):
            depth += 1
            out.append(U if color else "【")
        out.append(text[pos])
    body = "".join(out) + (R if color else "")
    lines = [body, ""]
    if not fs:
        lines.append("指摘はありません。")
    for i, f in enumerate(fs, 1):
        try:
            name = taxonomy.get(f.category).name
        except KeyError:
            name = ""
        extra = f"  投票 {len(f.votes)}" if f.votes else ""
        lines.append(f"{BOLD}[{i}] {f.category} {name}  重さ{f.severity}{extra}{R}")
        lines.append(f"    「{f.quote}」 ({f.start}〜{f.end})")
        if f.reason:
            lines.append(f"    理由: {f.reason}")
        lines.append(f"    修正例: {f.suggestion if f.suggestion else '(削除)'}")
    s = result.summary
    lines.append("")
    lines.append(f"{DIM}指摘 {s['count']}件  密度 {s['density_per_1k']} /1000字  判定: {_judge_label(result.meta)}{R}")
    for note in result.meta.get("notes", []):
        lines.append(f"{DIM}注: {note}{R}")
    if result.meta.get("dropped_findings"):
        lines.append(f"{DIM}注: 引用が本文に見つからず捨てた指摘が {result.meta['dropped_findings']}件あります{R}")
    if result.meta.get("prev_paragraph_quotes"):
        lines.append(f"{DIM}注: 直前の段落 (参考として渡した部分) を引用した指摘 {result.meta['prev_paragraph_quotes']}件は除きました{R}")
    for w in result.meta.get("warnings", []):
        lines.append(f"警告: {w}")
    return "\n".join(lines)


def _judge_label(meta: dict) -> str:
    j = meta.get("judge")
    return ", ".join(j) if isinstance(j, list) else str(j)


# ---------- 共通オプション ----------

def _add_judge_opts(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("ジャッジ")
    g.add_argument("--model", help="ジャッジのモデル。省略時は標準の判定役 Gemini (gemini-4-neon-medium) を Antigravity CLI (agy) か GEMINI_API_KEY で使う。例: agy:gemini-4-neon-medium, gemini:gemini-4-neon-medium, anthropic:claude-sonnet-5-5, openai:gpt-4.1-mini, replay:<フォルダ>, mock")
    g.add_argument("--base-url", help="OpenAI 互換サーバーの URL。例: http://localhost:11434/v1。この接続先に OPENAI_API_KEY は送らず、IWAKAN_API_KEY を使う")
    g.add_argument("--api-key-env", help="--base-url の接続先に送るキーの環境変数名 (既定: IWAKAN_API_KEY)")
    g.add_argument("--judges", help="複数ジャッジの多数決。カンマ区切りでモデルを指定")
    g.add_argument("--min-votes", type=int, help="多数決で残すのに必要な票数 (既定は過半数)")
    g.add_argument("--taxonomy", help="分類表の YAML (既定は同梱の taxonomy.yaml)")
    g.add_argument("--no-cache", action="store_true", help="キャッシュを使わない")
    g.add_argument("--prompt-version", help="プロンプトのバージョン (既定は 0.3.0。例: 0.4.0)")
    g.add_argument("--max-chars", type=int, help="長文を分けるときの1回あたりの上限の字数 (既定: 2000)")
    g.add_argument("--triage-model", help="2段階で判定する: 先にこの軽いモデルで判定し、指摘がなかった部分は本命のモデルに送らない (既定: 使わない。見落としが増えることがある)")
    g.add_argument("--triage-audit", type=float, default=0.0, help="--triage-model で指摘がなかった部分のうち、本命のモデルにも送って確かめる割合 (0〜1、既定 0)")
    f = p.add_argument_group("分類")
    f.add_argument("--only", help="この分類だけを判定する。例: L1,R1")
    f.add_argument("--skip", help="この分類を判定しない。例: D4")
    f.add_argument("--use", help="用途の既定で分類を無効にする。同梱の分類表では chat (会話)、fiction (創作)、tech (技術文)。--taxonomy の分類表の用途も使える")
    c = p.add_argument_group("費用")
    c.add_argument("--max-cost", type=float, help="見積もりがこの金額 (USD) を超えたら実行しない")
    c.add_argument("--price-in", type=float, help="入力の単価 (USD / 100万トークン)")
    c.add_argument("--price-out", type=float, help="出力の単価 (USD / 100万トークン)")


_opened: list = []  # このプロセスで作ったジャッジ (main の終わりに閉じる)


def _judge_from_args(a):
    j = _make_judge_from_args(a)
    _opened.append(j)
    return j


def _make_judge_from_args(a):
    if a.api_key_env and not a.base_url:
        raise ValueError("--api-key-env は --base-url と一緒に指定してください (OpenAI 本体には OPENAI_API_KEY を使います)")
    return make_judge(
        a.model,
        judges=_split_ids(a.judges),
        base_url=a.base_url,
        api_key_env=a.api_key_env,
        taxonomy=a.taxonomy,
        cache=not a.no_cache,
        min_votes=a.min_votes,
        prompt_version=a.prompt_version,
        max_chars=a.max_chars,
        concurrency=getattr(a, "concurrency", None),
        triage_model=getattr(a, "triage_model", None),
        triage_audit=getattr(a, "triage_audit", 0.0) or 0.0,
    )


def _filter_kw(a) -> dict:
    return {"only": _split_ids(a.only), "skip": _split_ids(a.skip), "use": a.use}


def _cost_models(a) -> list:
    """見積もりに入れるモデル。2段階の判定では、軽いモデルと本命の両方を全部に送った場合 (上限) で見積もる。"""
    models = _split_ids(a.judges) or [a.model]
    if getattr(a, "triage_model", None):
        models = [*models, a.triage_model]
    return models


def _prompt_kw(a) -> dict:
    return {"prompt_version": a.prompt_version} if getattr(a, "prompt_version", None) else {}


def _guard_cost(a, texts, contexts, *, compare: bool = False) -> None:
    if a.max_cost is None:
        return
    models = _cost_models(a)
    est = estimate(
        texts, contexts, taxonomy=load_taxonomy(a.taxonomy), judges=len(models), compare=compare,
        price_in=a.price_in, price_out=a.price_out, max_chars=a.max_chars or DEFAULT_MAX_CHARS,
        thinking_tokens=thinking_tokens_for(models), **_prompt_kw(a), **_filter_kw(a),
    )
    if est.cost_usd is None:
        raise ValueError(
            "--max-cost を使うには単価が必要です。--price-in と --price-out (USD / 100万トークン) "
            "か、環境変数 IWAKAN_PRICE_IN / IWAKAN_PRICE_OUT で指定してください。"
        )
    if est.cost_usd > a.max_cost:
        raise ValueError(f"見積もり ${est.cost_usd} が上限 ${a.max_cost} を超えるため、実行しません。")


class _Progress:
    """端末のとき、標準エラーに進み具合を1行で出す (書き出しの順とは関係なく、終わった件数)。"""

    def __init__(self, total: int):
        self.total, self.n, self.errors, self.cached = total, 0, 0, 0
        self.lock = threading.Lock()

    def done(self, fut) -> None:
        try:
            d = fut.result()
        except Exception:  # noqa: BLE001 - 例外は書き出しのときに出る
            d = {"error": True}
        with self.lock:
            self.n += 1
            self.errors += "error" in d
            self.cached += bool(d.get("meta", {}).get("cached"))
            sys.stderr.write(f"\r{self.n}/{self.total}件 (エラー {self.errors}件、キャッシュ {self.cached}件)")
            sys.stderr.flush()

    def end(self) -> None:
        sys.stderr.write("\n")


# ---------- サブコマンド ----------

def cmd_check(a) -> int:
    if not a.text:
        _refuse_same_file(a.out, [a.input])
    kind, content = _read_input(a.input, literal=a.text)
    tax = load_taxonomy(a.taxonomy)
    if kind == "jsonl":
        rows = _jsonl_rows(content)
        texts = [str(r.get(a.field, "")) for r in rows]
        # 本文の列がない行は、空の本文として「指摘なし」にせず、エラー行にする (列名の指定違いで CI が通らないように)
        missing = {i for i, r in enumerate(rows) if r.get(a.field) is None}
        contexts = [(r.get(a.context_field) if a.context_field else None) or a.context for r in rows]
        _guard_cost(a, texts, contexts)
        judge = _judge_from_args(a)
        kw = _filter_kw(a)

        def run(i: int) -> dict:
            try:
                if i in missing:
                    raise JudgeError(f"列 {a.field} がありません。本文の列は --field で指定します")
                res = judge.check(texts[i], contexts[i], source_model=a.source_model, **kw)
                d = res.to_dict()
            except JudgeError as e:
                d = {"error": str(e)}
            d = {"index": i, **({"id": rows[i]["id"]} if "id" in rows[i] else {}), **d}
            return d

        # 送る順: context のある行とない行をまとめて送る (指示と例の部分が同じ呼び出しが続き、
        # プロンプトのキャッシュが効きやすい)。各まとまりの最初の1件を先に送り、終わってから残りを並列に送る
        has_ctx = [bool(c and str(c).strip()) for c in contexts]
        order = sorted(range(len(rows)), key=lambda i: has_ctx[i])
        leaders = [i for k, i in enumerate(order) if k == 0 or has_ctx[order[k - 1]] != has_ctx[i]]
        progress = _Progress(len(rows)) if sys.stderr.isatty() and len(rows) > 1 else None

        # 書き出しは終わった順ではなく入力の順に、1件ずつ (途中で止まっても、それまでの結果は残る)
        count = errors = total = 0
        hit_fail = False
        sink = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
        try:
            with ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
                futures: dict = {}

                def submit(i: int) -> None:
                    futures[i] = ex.submit(run, i)
                    if progress:
                        futures[i].add_done_callback(progress.done)

                for i in leaders:
                    submit(i)
                if len(rows) > len(leaders):
                    wait([futures[i] for i in leaders])
                for i in order:
                    if i not in futures:
                        submit(i)
                for d in (futures[i].result() for i in range(len(rows))):
                    sink.write(json.dumps(d, ensure_ascii=False) + "\n")
                    sink.flush()
                    count += 1
                    errors += "error" in d
                    total += d.get("summary", {}).get("count", 0)
                    if a.fail_on is not None and any(f["severity"] >= a.fail_on for f in d.get("findings", [])):
                        hit_fail = True
        finally:
            if a.out:
                sink.close()
            if progress:
                progress.end()
        print(f"{count}件を診断しました (指摘 {total}件、エラー {errors}件)", file=sys.stderr)
        # --fail-on (CI での実行) では、判定できなかった行が1件でもあれば、指摘の有無より先に終了コード2にする
        if errors and (a.fail_on is not None or errors == count):
            return EXIT_ERROR
        if hit_fail:
            return EXIT_FOUND
        return 0

    text = content.rstrip("\n") if a.input == "-" else content
    _guard_cost(a, [text], [a.context])
    judge = _judge_from_args(a)
    res = judge.check(text, a.context, source_model=a.source_model, **_filter_kw(a))
    if a.json:
        print(res.to_json(indent=2))
    else:
        print(render(res, tax, color=_use_color(sys.stdout)))
    if a.fail_on is not None and any(f.severity >= a.fail_on for f in res.findings):
        return EXIT_FOUND
    return 0


def cmd_compare(a) -> int:
    _, ta = _read_input(a.a, literal=a.text)
    _, tb = _read_input(a.b, literal=a.text)
    _guard_cost(a, [ta, tb], [a.context, a.context], compare=True)
    judge = _judge_from_args(a)
    c = compare_with(judge, ta, tb, a.context, **_filter_kw(a))
    if a.json:
        print(c.to_json(indent=2))
        return 0
    tax = load_taxonomy(a.taxonomy)
    color = _use_color(sys.stdout)
    names = {"a": "A の方が自然", "b": "B の方が自然", "tie": "引き分け"}
    print(f"結果 (密度): {names[c.density_winner]}  A {c.density_a} / B {c.density_b} (1000字あたりの指摘数)  長さの比 {c.length_ratio}")
    print(f"並べて尋ねた答え: {names[c.winner]}  (A→B の順: {c.order_votes[0]}、B→A の順: {c.order_votes[1]})")
    for w in c.warnings:
        print(f"警告: {w}")
    print("\n== A ==")
    print(render(c.a, tax, color=color))
    print("\n== B ==")
    print(render(c.b, tax, color=color))
    return 0


def cmd_unfold(a) -> int:
    from .providers import make_provider
    from .unfold import render_unfold, unfold

    kind, content = _read_input(a.input, literal=a.text)
    if a.api_key_env and not a.base_url:
        raise ValueError("--api-key-env は --base-url と一緒に指定してください")
    provider = make_provider(a.model, base_url=a.base_url, api_key_env=a.api_key_env)
    if kind == "jsonl":
        rows = _jsonl_rows(content)
        sink = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout

        def run(i: int) -> dict:
            r = rows[i]
            try:
                if r.get(a.field) is None:
                    raise ValueError(f"列 {a.field} がありません。本文の列は --field で指定します")
                d = unfold(provider, str(r[a.field]), min_ratio=a.min_ratio, min_chars=a.min_chars).to_dict()
            except (ProviderError, ValueError) as e:
                d = {"error": str(e)}
            return {"index": i, **({"id": r["id"]} if "id" in r else {}), **d}

        n = errors = total = 0
        try:
            with ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
                for d in ex.map(run, range(len(rows))):
                    sink.write(json.dumps(d, ensure_ascii=False) + "\n")
                    sink.flush()
                    n += 1
                    errors += "error" in d
                    total += d.get("summary", {}).get("count", 0)
        finally:
            if a.out:
                sink.close()
        print(f"{n}件を書き直して比べました (指摘 {total}件、エラー {errors}件)", file=sys.stderr)
        return EXIT_ERROR if errors and errors == n else 0
    text = content.rstrip("\n") if a.input == "-" else content
    res = unfold(provider, text, min_ratio=a.min_ratio, min_chars=a.min_chars)
    if a.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(render_unfold(res, top=a.top))
    return 0


def cmd_estimate(a) -> int:
    kind, content = _read_input(a.input, literal=a.text)
    if kind == "jsonl":
        rows = _jsonl_rows(content)
        texts = [str(r.get(a.field, "")) for r in rows]
        contexts = [(r.get(a.context_field) if a.context_field else None) or a.context for r in rows]
    else:
        texts, contexts = [content], [a.context]
    models = _cost_models(a)
    n = len(models)
    est = estimate(
        texts, contexts, taxonomy=load_taxonomy(a.taxonomy), judges=n,
        price_in=a.price_in, price_out=a.price_out, max_chars=a.max_chars or DEFAULT_MAX_CHARS,
        thinking_tokens=thinking_tokens_for(models), **_prompt_kw(a), **_filter_kw(a),
    )
    if a.json:
        print(json.dumps(est.to_dict(), ensure_ascii=False, indent=2))
        return 0
    print(f"文: {est.texts}件  呼び出し: {est.calls}回 (ジャッジ {n}つ)")
    print(f"入力: 約{est.input_tokens:,}トークン (うち固定部分 約{est.fixed_tokens_per_call:,}/回)")
    think = f" (うち思考 約{est.thinking_tokens_per_call:,}/回)" if est.thinking_tokens_per_call else ""
    print(f"出力: 約{est.output_tokens:,}トークン{think}")
    if est.cost_usd is None:
        print("金額: 単価が未指定のため出していません (--price-in / --price-out で USD / 100万トークンを指定)")
    else:
        print(f"金額: 約${est.cost_usd} (入力 ${est.price_in} / 出力 ${est.price_out} per 100万トークン)")
    print("注: トークン数は文字数からの概算です。思考トークンは思考レベルごとの目安で、実際とは大きく違うことがあります。キャッシュ済みの分も数えています。")
    return 0


def _duration(s: str) -> float:
    units = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    try:
        return float(s[:-1]) * units[s[-1]] if s and s[-1] in units else float(s) * 86400
    except ValueError:
        raise ValueError(f"期間の書き方が正しくありません: {s} (例: 30d、12h)") from None


def cmd_cache_info(a) -> int:
    from .cache import Cache

    c = Cache(a.cache_file)
    try:
        st = c.stats()
    finally:
        c.close()
    print(f"{st['path']}\n{st['entries']}件、{st['bytes'] / 1_000_000:.1f} MB")
    return 0


def cmd_cache_prune(a) -> int:
    from .cache import Cache

    if a.older_than is None and a.max_entries is None:
        raise ValueError("--older-than か --max-entries を指定してください")
    c = Cache(a.cache_file)
    try:
        n = c.prune(older_than=_duration(a.older_than) if a.older_than else None, max_entries=a.max_entries,
                    dry_run=a.dry_run, vacuum=a.vacuum)
    finally:
        c.close()
    print(f"{n}件を{'消す対象です (--dry-run のため消していません)' if a.dry_run else '消しました'}")
    return 0


def cmd_taxonomy(a) -> int:
    tax = load_taxonomy(a.taxonomy)
    if a.json:
        print(json.dumps(
            {"version": tax.version, "categories": [c.__dict__ | {"examples": list(c.examples)} for c in tax.categories],
             "uses": tax.uses}, ensure_ascii=False, indent=2))
        return 0
    if a.use and a.use not in tax.uses:
        raise ValueError(f"用途 {a.use!r} は分類表にありません ({', '.join(tax.uses)})")
    disabled = set(tax.uses.get(a.use, {}).get("disabled", [])) if a.use else set()
    focus = set(tax.uses.get(a.use, {}).get("focus", [])) if a.use else set()
    print(f"違和感の分類表 (バージョン {tax.version})")
    for c in tax.categories:
        flags = []
        if not c.enabled:
            flags.append("無効")
        if c.id in disabled:
            flags.append(f"{a.use} では無効")
        if c.id in focus:
            flags.append(f"{a.use} で多い")
        if c.needs_context:
            flags.append("context が必要")
        flag = f"  [{'、'.join(flags)}]" if flags else ""
        print(f"\n{c.id}  {c.name}{flag}")
        print(f"    {c.definition}")
        for ex in c.examples:
            ctx = f"({ex['context']}) " if ex.get("context") else ""
            print(f"    悪い例: {ctx}{ex['bad']}")
            print(f"    直した例: {ex.get('good') or '(削除)'}")
    print("\n重さ: " + "、".join(f"{k} = {v}" for k, v in sorted(tax.severity.items())))
    return 0


def cmd_rules(a) -> int:
    from .rules import build_rules, input_files, iter_results

    # --out が入力と同じファイルなら止める。ただし、ディレクトリの中にある --out が前回の rules の JSON 出力なら、
    # 入力から外して続ける (同じコマンドを再実行できるように)。直接指定したファイルは外さない
    explicit = [Path(p) for p in a.inputs if not os.path.isdir(p)]
    files = [
        f for f in input_files(a.inputs)
        if f in explicit or not (_same_path(a.out, f) and _is_rules_output(f))
    ]
    _refuse_same_file(a.out, [str(f) for f in files])
    rs = build_rules(
        iter_results(files), taxonomy=load_taxonomy(a.taxonomy), min_count=a.min_count, top=a.top,
        examples=a.examples, min_confidence=a.min_confidence, min_severity=a.min_severity,
    )
    text = json.dumps(rs.to_dict(), ensure_ascii=False, indent=2) + "\n" if a.format == "json" else rs.to_markdown(a.title)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    msg = f"{rs.texts}件の文、{rs.findings}件の指摘から {len(rs.rules)}件のルールを作りました"
    if rs.skipped_rows:
        msg += f" (結果として読めない行 {rs.skipped_rows}件は飛ばしました)"
    print(msg, file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="iwakan", description="AIが書いた日本語の違和感を、箇所・分類・理由・修正例で返します。")
    p.add_argument("--version", action="version", version=f"iwakan {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="文を診断する")
    c.add_argument("input", help='文字列、ファイル、"-" (標準入力)、または .jsonl (バッチ)')
    c.add_argument("--text", action="store_true", help="input をファイル名として扱わず、文字列そのものとして診断する")
    c.add_argument("--context", help="場面や人物設定 (敬語・口調の判定に使う)")
    c.add_argument("--json", action="store_true", help="JSON で出力する")
    c.add_argument("--fail-on", type=int, choices=[1, 2, 3], help="この重さ以上の指摘があれば終了コード1")
    c.add_argument("--source-model", help="診断対象を生成したモデル (同じ系列のジャッジなら警告する)")
    b = c.add_argument_group("バッチ (.jsonl)")
    b.add_argument("--field", default="text", help="本文の列 (既定: text)")
    b.add_argument("--context-field", help="context の列")
    b.add_argument("--out", help="結果の書き出し先 (.jsonl)。省くと標準出力")
    b.add_argument("--concurrency", type=int, default=4, help="プロバイダへ同時に送る数 (バッチの行と長文の分割を合わせた数。既定: 4)")
    _add_judge_opts(c)
    c.set_defaults(func=cmd_check)

    m = sub.add_parser("compare", help="2つの文を比べる")
    m.add_argument("a")
    m.add_argument("b")
    m.add_argument("--text", action="store_true", help="a と b を文字列そのものとして扱う")
    m.add_argument("--context")
    m.add_argument("--json", action="store_true")
    _add_judge_opts(m)
    m.set_defaults(func=cmd_compare)

    u = sub.add_parser("unfold", help="判定役に「あなたが悪いと思う文体で」書き直させ、大きく書き広げられた文を指摘する")
    u.add_argument("input", help='文字列、ファイル、"-" (標準入力)、または .jsonl (バッチ)')
    u.add_argument("--text", action="store_true", help="input を文字列そのものとして扱う")
    u.add_argument("--json", action="store_true", help="JSON で出力する (書き直しの全文を含む)")
    u.add_argument("--min-ratio", type=float, default=2.0, help="書き直しでこの倍率以上に広がった文を指摘する (既定: 2.0)")
    u.add_argument("--min-chars", type=int, default=10, help="これより短い文は指摘しない (既定: 10字)")
    u.add_argument("--top", type=int, help="広がりの大きい順に、この数だけ表示する")
    u.add_argument("--model", help="判定役のモデル (check と同じ書き方。例: anthropic:claude-opus-5-5, replay:<フォルダ>)")
    u.add_argument("--base-url", help="OpenAI 互換サーバーの URL")
    u.add_argument("--api-key-env", help="--base-url の接続先に送るキーの環境変数名")
    ub = u.add_argument_group("バッチ (.jsonl)")
    ub.add_argument("--field", default="text", help="本文の列 (既定: text)")
    ub.add_argument("--out", help="結果の書き出し先 (.jsonl)。省くと標準出力")
    ub.add_argument("--concurrency", type=int, default=4, help="同時に処理する行の数 (既定: 4)")
    u.set_defaults(func=cmd_unfold)

    e = sub.add_parser("estimate", help="実行前にトークン数と費用の目安を出す")
    e.add_argument("input")
    e.add_argument("--text", action="store_true", help="input を文字列そのものとして扱う")
    e.add_argument("--model", help="思考トークンの目安を決めるために使う (思考レベル付きのモデル名)")
    e.add_argument("--max-chars", type=int, help="長文を分けるときの上限の字数")
    e.add_argument("--context")
    e.add_argument("--field", default="text")
    e.add_argument("--context-field")
    e.add_argument("--json", action="store_true")
    e.add_argument("--judges", help="ジャッジの数を数えるために使う (カンマ区切り)")
    e.add_argument("--triage-model", help="2段階の判定の軽いモデル (全部の部分を本命にも送った場合の上限で見積もる)")
    e.add_argument("--prompt-version", help="プロンプトのバージョン (固定部分のトークン数が変わる)")
    e.add_argument("--taxonomy")
    e.add_argument("--only")
    e.add_argument("--skip")
    e.add_argument("--use")
    e.add_argument("--price-in", type=float)
    e.add_argument("--price-out", type=float)
    e.set_defaults(func=cmd_estimate)

    r = sub.add_parser("rules", help="check の結果を集計して、書き方ルール (CLAUDE.md などに貼る) を作る")
    r.add_argument("inputs", nargs="+", help="check の結果 (--json の .json、--out の .jsonl) か、それを含むディレクトリ")
    r.add_argument("--format", choices=["md", "json"], default="md")
    r.add_argument("--min-count", type=int, default=1, help="この件数より少ない分類はルールにしない")
    r.add_argument("--top", type=int, help="件数の多い順に、この数の分類だけ出す")
    r.add_argument("--examples", type=int, default=3, help="分類ごとの例の数")
    r.add_argument("--min-confidence", type=float, default=0.0, help="確信度がこれより低い指摘は数えない")
    r.add_argument("--min-severity", type=int, default=1, choices=[1, 2, 3], help="重さがこれより低い指摘は数えない")
    r.add_argument("--title", default="日本語の書き方", help="Markdown の見出し")
    r.add_argument("--taxonomy", help="分類表のファイル (省略時は同梱のもの)")
    r.add_argument("--out", help="出力先のファイル")
    r.set_defaults(func=cmd_rules)

    k = sub.add_parser("cache", help="キャッシュの件数を見る、古いものを消す")
    ksub = k.add_subparsers(dest="cache_cmd", required=True)
    ki = ksub.add_parser("info", help="件数と大きさを表示する")
    ki.set_defaults(func=cmd_cache_info)
    kp = ksub.add_parser("prune", help="古い応答を消す (保存した時刻で判断します)")
    kp.add_argument("--older-than", help="この期間より前に保存したものを消す (例: 30d、12h)")
    kp.add_argument("--max-entries", type=int, help="新しい順にこの件数だけ残す")
    kp.add_argument("--dry-run", action="store_true", help="消す件数だけ表示し、消さない")
    kp.add_argument("--vacuum", action="store_true", help="消したあとファイルを小さくする (VACUUM)")
    kp.set_defaults(func=cmd_cache_prune)
    for x in (ki, kp):
        x.add_argument("--cache-file", help="キャッシュのファイル (省略時は既定の場所)")

    t = sub.add_parser("taxonomy", help="分類表を表示する")
    t.add_argument("--taxonomy")
    t.add_argument("--use")
    t.add_argument("--json", action="store_true")
    t.set_defaults(func=cmd_taxonomy)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["hook"]:  # Claude Code のフックから呼ぶ (iwakan hook stop)
        from .hook import main as hook_main
        return hook_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    finally:
        while _opened:
            _release(_opened.pop())


def _run(args) -> int:
    try:
        return args.func(args)
    except (JudgeError, ProviderError, ValueError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return EXIT_ERROR
    except BrokenPipeError:  # `| head` などで出力先が閉じられた
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
