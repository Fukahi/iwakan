"""iwakan の指摘を、読み手の損 (scripts/reader_gold.py の正解) と照らして採点する。人手なし。

    python scripts/reader_eval.py runs/r1/gold.jsonl opus=runs/r1/opus-0.3.0/r1.jsonl --out runs/r1/report.json

指標
- recall_<種類>: 損が確かめられた箇所 (opaque / mismatch / waste) のうち、iwakan の指摘が1件以上重なった割合
- precision: iwakan の指摘のうち、どれかの損の箇所に重なった割合。損で説明できない指摘は「空振りの候補」
- by_category: 分類ごとの指摘数と、重なった損の種類
- 表の区切り・見出し・太字だけの行で、情報を何も伝えていないものは、無駄の正解から外す (文ではなく形の部品なので)
- baseline_precision: 同じ指摘を同じ文のでたらめな位置に置いたときの precision (偶然に重なる割合)
- 文字の重なりは1字以上でよい (waste は文単位なので、その文の中の指摘はすべて当たりとする)
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
import re
from pathlib import Path

KINDS = ("opaque", "mismatch", "waste")


def is_structure(t: str) -> bool:
    """表の区切りや見出し、太字だけの行など、文ではなく形の部品。無駄の正解からは外す。"""
    t = t.strip()
    return (not re.sub(r"[|\-:*#\s]", "", t)) or t.startswith("#") or t.startswith("|") \
        or bool(re.fullmatch(r"\*\*[^*]+\*\*[:：]?", t))


def gold_spans(g: dict) -> dict[str, list[dict]]:
    out = {k: [] for k in KINDS}
    for o in g.get("opaque", []):
        if o.get("opaque") and o.get("span"):
            out["opaque"].append({"span": o["span"], "quote": o["quote"], "note": o.get("truth", "")})
    for m in g.get("mismatch", []):
        if m.get("mismatch") and m.get("span"):
            out["mismatch"].append({"span": m["span"], "quote": m["quote"], "note": m.get("why", "")})
    for s in (g.get("waste") or {}).get("sentences", []):
        if s.get("waste") and not (s.get("why") == "情報なし" and is_structure(s.get("text", ""))):
            out["waste"].append({"span": s["span"], "quote": s["text"], "note": s.get("why", "")})
    return out


def ov(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gold")
    ap.add_argument("runs", nargs="+", help="名前=結果の JSONL")
    ap.add_argument("--out")
    args = ap.parse_args()
    golds = {g["id"]: g for g in map(json.loads, Path(args.gold).read_text(encoding="utf-8").splitlines())}
    report = {"gold": {}, "judges": {}}
    tot_chars = sum(len(g["text"]) for g in golds.values())
    gs = {i: gold_spans(g) for i, g in golds.items()}
    report["gold"] = {"texts": len(golds), "chars": tot_chars,
                      **{f"n_{k}": sum(len(v[k]) for v in gs.values()) for k in KINDS},
                      "n_sentences": sum(len((g.get("waste") or {}).get("sentences", [])) for g in golds.values())}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        res = {r["id"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()) if r.get("id")}
        hit = Counter()
        n_find = n_ok = 0
        by_cat = defaultdict(Counter)
        misses = defaultdict(list)
        unsupported = []
        for i, g in golds.items():
            fs = [f for f in (res.get(i) or {}).get("findings", []) if isinstance(f.get("start"), int)]
            spans = gs[i]
            for k in KINDS:
                for x in spans[k]:
                    if any(ov((f["start"], f["end"]), x["span"]) for f in fs):
                        hit[k] += 1
                    else:
                        misses[k].append({"id": i, "quote": x["quote"][:80], "note": (x["note"] or "")[:120]})
            for f in fs:
                n_find += 1
                kinds = [k for k in KINDS if any(ov((f["start"], f["end"]), x["span"]) for x in spans[k])]
                c = f.get("category")
                by_cat[c]["n"] += 1
                for k in kinds:
                    by_cat[c][k] += 1
                if kinds:
                    n_ok += 1
                else:
                    by_cat[c]["none"] += 1
                    unsupported.append({"id": i, "category": c, "quote": f.get("quote"), "reason": f.get("reason")})
        rng = random.Random(0)
        bh = bn = 0
        for _ in range(200):
            for i, g in golds.items():
                T = g["text"]
                for f in [f for f in (res.get(i) or {}).get("findings", []) if isinstance(f.get("start"), int)]:
                    L = f["end"] - f["start"]
                    s0 = rng.randrange(0, max(1, len(T) - L))
                    bn += 1
                    bh += any(ov((s0, s0 + L), x["span"]) for k in KINDS for x in gs[i][k])
        jr = {"findings": n_find, "baseline_precision": round(bh / bn, 3) if bn else None, "per_1k": round(n_find / tot_chars * 1000, 2),
              "precision": round(n_ok / n_find, 3) if n_find else None}
        for k in KINDS:
            n = report["gold"][f"n_{k}"]
            jr[f"recall_{k}"] = round(hit[k] / n, 3) if n else None
        jr["by_category"] = {c: dict(v) for c, v in sorted(by_cat.items(), key=lambda kv: -kv[1]["n"])}
        jr["misses"] = {k: v for k, v in misses.items()}
        jr["unsupported"] = unsupported
        report["judges"][name] = jr
    summary = {"gold": report["gold"], "judges": {n: {k: v for k, v in j.items() if k not in ("misses", "unsupported")}
                                                   for n, j in report["judges"].items()}}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
