"""check の結果を集計して、CLAUDE.md などに貼れる書き方ルールを作る (iwakan rules)。

LLM は呼ばない。ルールの文は分類表の rule (なければ名前と説明) から作り、
例は指摘の quote → suggestion から、よく出るものを選ぶ。片方がもう片方を含む引用は、ほかに例がないときだけ使う。
"""
from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from . import __version__
from .taxonomy import Taxonomy, load_taxonomy


@dataclass
class Example:
    bad: str
    good: str  # 空文字は「削除」
    count: int


@dataclass
class Rule:
    id: str
    name: str
    rule: str
    count: int  # 指摘の件数
    texts: int  # この分類の指摘があった文の数
    avg_severity: float
    avg_confidence: float | None
    top_quotes: list[dict] = field(default_factory=list)  # {"quote", "count"}
    examples: list[Example] = field(default_factory=list)


@dataclass
class RuleSet:
    texts: int  # 集計した文の数
    findings: int  # 集計した指摘の数
    skipped_rows: int  # エラーなどで読み飛ばした行
    rules: list[Rule]
    taxonomy_version: str

    def to_dict(self) -> dict:
        return {"iwakan_version": __version__, "taxonomy_version": self.taxonomy_version, "texts": self.texts,
                "findings": self.findings, "skipped_rows": self.skipped_rows,
                "rules": [asdict(r) for r in self.rules]}

    def to_markdown(self, title: str = "日本語の書き方") -> str:
        lines = [f"## {title}", "",
                 f"<!-- iwakan rules: {self.texts}件の文、{self.findings}件の指摘から作成 "
                 f"(iwakan {__version__}、分類表 {self.taxonomy_version}) -->", ""]
        if not self.rules:
            lines.append("(条件に合う指摘はありませんでした)")
        for r in self.rules:
            lines.append(f"- **{r.rule}** ({r.id} {r.name}、{r.count}件)")
            for ex in r.examples:
                good = f"「{ex.good}」" if ex.good else "(削除)"
                lines.append(f"  - 「{_one_line(ex.bad)}」→ {_one_line(good)}")
        return "\n".join(lines) + "\n"


def _one_line(s: str) -> str:
    return " ".join(s.split())


def _norm(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", s).split())


def input_files(paths: Iterable[str | Path]) -> list[Path]:
    """入力のファイル一覧。ディレクトリは中の *.json と *.jsonl に展開する。"""
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(x for x in p.rglob("*") if x.suffix in (".json", ".jsonl") and x.is_file())
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(f"見つかりません: {p}")
    return files


def iter_results(paths: Iterable[str | Path]) -> Iterable[dict | None]:
    """結果の JSON / JSONL を読む。ディレクトリは中の *.json と *.jsonl を順に読む。
    check のエラー行や壊れた行は None を返す (件数として数える)。
    check の結果でも エラー行でもないもの (リプレイのプロンプトや応答など) は黙って飛ばす。"""
    for f in input_files(paths):
        text = f.read_text(encoding="utf-8")
        if f.suffix == ".jsonl":
            objs = []
            for line in text.splitlines():
                if line.strip():
                    try:
                        objs.append(json.loads(line))
                    except json.JSONDecodeError:
                        objs.append(None)
        else:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = None
            objs = data if isinstance(data, list) else [data]
        for o in objs:
            if _is_result(o):
                yield o
            elif o is None or (isinstance(o, dict) and "error" in o):
                yield None


def _is_result(o) -> bool:
    return isinstance(o, dict) and isinstance(o.get("findings"), list) and "length" in o and "meta" in o


def build_rules(
    results: Iterable[dict | None],
    *,
    taxonomy: Taxonomy | None = None,
    min_count: int = 1,
    top: int | None = None,
    examples: int = 3,
    min_confidence: float = 0.0,
    min_severity: int = 1,
) -> RuleSet:
    tax = taxonomy or load_taxonomy()
    n_texts = n_findings = skipped = 0
    by_cat: dict[str, list[dict]] = defaultdict(list)
    texts_with: Counter = Counter()
    for r in results:
        if r is None:
            skipped += 1
            continue
        n_texts += 1
        seen = set()
        for f in r["findings"]:
            cat = str(f.get("category", "")).upper()
            if not cat or not f.get("quote"):
                continue
            if int(f.get("severity", 1)) < min_severity:
                continue
            conf = f.get("confidence")
            # 確信度のない指摘は、--min-confidence を指定したときは数えない (条件を満たすか分からないため)
            if min_confidence > 0 and (not isinstance(conf, (int, float)) or conf < min_confidence):
                continue
            by_cat[cat].append(f)
            n_findings += 1
            seen.add(cat)
        texts_with.update(seen)

    rules: list[Rule] = []
    for cat, fs in by_cat.items():
        if len(fs) < min_count:
            continue
        try:
            c = tax.get(cat)
            name, sentence = c.name, c.rule or f"{c.name}を避ける。{c.definition}"
        except KeyError:
            name, sentence = cat, f"分類 {cat} の指摘を避ける。"
        quotes = Counter(_norm(f["quote"]) for f in fs)
        first_form = {}
        for f in fs:
            first_form.setdefault(_norm(f["quote"]), f["quote"])
        pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for f in fs:
            pairs[(_norm(f["quote"]), _norm(f.get("suggestion") or ""))].append(f)

        def score(item):
            (_, sug), group = item
            best = max(int(g.get("severity", 1)) * (g.get("confidence") or 0.5) for g in group)
            return (bool(sug), len(group), best)

        # 同じ引用は1回だけ。片方がもう片方を含む引用 (「ことができます」と「確認することができます」) は
        # ほぼ同じ例なので後回しにし、例が足りないときだけ使う
        picked: list[tuple[str, list[dict]]] = []
        overlapping: list[tuple[str, list[dict]]] = []
        seen_quotes: set[str] = set()
        for (q, _), group in sorted(pairs.items(), key=score, reverse=True):
            if q in seen_quotes:
                continue
            seen_quotes.add(q)
            if any(q in p or p in q for p, _g in picked):
                overlapping.append((q, group))
            else:
                picked.append((q, group))
        exs = [
            Example(bad=group[0]["quote"], good=group[0].get("suggestion") or "", count=len(group))
            for _q, group in (picked + overlapping)[:examples]
        ]
        confs = [f["confidence"] for f in fs if isinstance(f.get("confidence"), (int, float))]
        rules.append(Rule(
            id=cat, name=name, rule=sentence, count=len(fs), texts=texts_with[cat],
            avg_severity=round(sum(int(f.get("severity", 1)) for f in fs) / len(fs), 2),
            avg_confidence=round(sum(confs) / len(confs), 2) if confs else None,
            top_quotes=[{"quote": first_form[q], "count": n} for q, n in quotes.most_common(5)],
            examples=exs,
        ))
    order = {cid: i for i, cid in enumerate(tax.ids)}
    rules.sort(key=lambda r: (-r.count, -r.avg_severity, order.get(r.id, 99)))
    if top:
        rules = rules[:top]
    return RuleSet(texts=n_texts, findings=n_findings, skipped_rows=skipped, rules=rules,
                   taxonomy_version=tax.version)
