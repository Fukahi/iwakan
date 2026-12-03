"""印付けページ (Artifact の db、コレクション labels) の印を、data/ の JSONL に書き出す。

1. 印を取り出す (Claude なら ArtifactData の list に out_dir を付けて、labels/<doc>.json を保存する)
2. python scripts/export_annotations.py <labels のフォルダか JSON/JSONL> data/items.jsonl \
       --out data/annotations.jsonl

出力は「文 × 注釈者」ごとに1行。findings の start / end は Unicode コードポイント単位の半開区間で、
iwakan の Finding と同じ形 (text[start:end] == quote)。
文章全体への指摘は start=0, end=文字数 で、"scope": "whole" が付く。印ごとのメモは "note"。済みにしていない文は既定で書き出さない (--include-drafts で含める)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ITEM_FIELDS = ("id", "use", "scene", "text", "source", "generator", "generator_family", "split", "license", "publish_check")


def load_labels(src: Path) -> list[dict]:
    docs: list[dict] = []
    if src.is_dir():
        for p in sorted(src.rglob("*.json")):
            docs.append(json.loads(p.read_text(encoding="utf-8")))
    else:
        raw = src.read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            docs = json.loads(raw)
        else:
            docs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    out = []
    for d in docs:
        if "item_id" not in d and isinstance(d.get("data"), dict):
            d = d["data"]
        if "item_id" in d:
            out.append(d)
    return out


def load_items(paths: list[str]) -> dict[str, dict]:
    items: dict[str, dict] = {}
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                items[r["id"]] = r
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", help="labels のフォルダ、または JSON 配列 / JSONL")
    ap.add_argument("items", nargs="+", help="items.jsonl")
    ap.add_argument("--out", default="-", help="出力先 (既定は標準出力)")
    ap.add_argument("--include-drafts", action="store_true", help="済みにしていない文も書き出す")
    args = ap.parse_args()

    items = load_items(args.items)
    rows, problems = [], []
    for d in load_labels(Path(args.labels)):
        it = items.get(d["item_id"])
        if it is None:
            problems.append(f"items にない文: {d['item_id']}")
            continue
        if not d.get("done") and not args.include_drafts:
            continue
        text = it["text"]
        findings = []
        for s in d.get("spans", []):
            start, end = int(s["start"]), int(s["end"])
            quote = text[start:end]
            if quote != s.get("quote"):
                problems.append(f"{d['item_id']}: 位置と引用が一致しない ({start}-{end})")
                continue
            sev = s.get("severity")
            if sev is None:
                problems.append(f"{d['item_id']}: 重さが未定の印がある ({s['category']})")
            f = {"start": start, "end": end, "quote": quote, "category": s["category"],
                 "severity": int(sev) if sev is not None else None}
            if s.get("whole"):
                f["scope"] = "whole"  # 文章全体への指摘
            if s.get("note"):
                f["note"] = s["note"]
            findings.append(f)
        if d.get("none") and findings:
            problems.append(f"{d['item_id']}: 「指摘なし」なのに印がある")
        row = {k: it.get(k) for k in ITEM_FIELDS}
        row.update({"annotator": d.get("annotator"), "done": bool(d.get("done")),
                    "none": bool(d.get("none")) and not findings, "findings": findings,
                    "note": d.get("note", ""), "updated_at": d.get("updated_at")})
        rows.append(row)

    rows.sort(key=lambda r: (list(items).index(r["id"]), r["annotator"] or ""))
    text_out = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if args.out == "-":
        sys.stdout.write(text_out)
    else:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text_out, encoding="utf-8")
    n_items = len({r["id"] for r in rows})
    print(f"{len(rows)} 行 ({n_items} 文、全 {len(items)} 文中)", file=sys.stderr)
    for p in problems:
        print("注意: " + p, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
