"""複数の判定役の指摘を、1件1行の表 (CSV) に並べて書き出す。指摘が妥当かを人が読んで確かめるため。

    python scripts/export_findings.py data/annotations_all.jsonl \
        gemini=runs/c2/0.3.0/r1.jsonl sonnet=runs/c2/claude-sonnet/r1.jsonl --out runs/c2/findings.csv

列
- text_id / use (fiction・tech) / text_kind (human=人間の文、rule=規則注入、llm=LLM 注入)
- judge (判定役) / category / severity / confidence / quote / context (前後30字、指摘箇所を【】で囲む)
- reason / suggestion
- vs_injection: 注入した文での、その指摘の扱い (hit=注入箇所を当てた、other=注入箇所以外への指摘)。人間の文では空
- injected_category / injected_quote: 注入した文なら、入れた不自然さ
- other_judges: 同じ箇所 (位置が重なる) を指摘した他の判定役
指摘が1件もない文も、判定役ごとに1行 (category が空) を出す。注入の見落としが分かるように。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval import overlap_ok  # noqa: E402


def load(p: str) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if r.get("id")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations")
    ap.add_argument("runs", nargs="+", help="名前=結果の JSONL")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gold = {}
    for a in map(json.loads, Path(args.annotations).read_text(encoding="utf-8").splitlines()):
        if a.get("annotator", "").startswith("inject:") and a.get("validation", {}).get("valid") is not False:
            gold[a["id"]] = a
    runs = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        runs[name] = load(path)
    ids = [i for i, g in gold.items() if g.get("split") == args.split and all(i in r for r in runs.values())]

    cols = ["text_id", "use", "text_kind", "judge", "category", "severity", "confidence", "quote", "context",
            "reason", "suggestion", "vs_injection", "injected_category", "injected_quote", "other_judges"]
    rows = []
    for iid in ids:
        g = gold[iid]
        text = g["text"]
        kind = "human" if g["kind"] == "negative" else ("llm" if "~llm" in iid else "rule")
        inj = g["findings"]
        for name, run in runs.items():
            fs = [f for f in run[iid].get("findings", []) if isinstance(f.get("start"), int)]
            base = {"text_id": iid, "use": g["use"], "text_kind": kind, "judge": name,
                    "injected_category": inj[0]["category"] if inj else "",
                    "injected_quote": inj[0]["quote"] if inj else ""}
            if not fs:
                rows.append({**base, "vs_injection": "missed" if inj else ""})
                continue
            for f in fs:
                s, e = f["start"], f["end"]
                ctx = text[max(0, s - 30):s] + "【" + text[s:e] + "】" + text[e:e + 30]
                others = [n for n, r in runs.items() if n != name and any(
                    isinstance(x.get("start"), int) and overlap_ok(f, x) for x in r[iid].get("findings", []))]
                vs = ""
                if inj:
                    vs = "hit" if any(overlap_ok(f, x) for x in inj) else "other"
                rows.append({**base, "category": f.get("category"), "severity": f.get("severity"),
                             "confidence": f.get("confidence"), "quote": f.get("quote"),
                             "context": ctx.replace("\n", " / "), "reason": f.get("reason"),
                             "suggestion": f.get("suggestion"), "vs_injection": vs,
                             "other_judges": ",".join(others)})
    with open(args.out, "w", encoding="utf-8-sig", newline="") as fo:  # BOM つき: Excel で文字化けしない
        w = csv.DictWriter(fo, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} 行 ({len(ids)} 文 × {len(runs)} 判定役) -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
