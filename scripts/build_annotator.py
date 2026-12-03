"""印付けページ (annotate/dist/) を作る。

items.jsonl のうち、ページに出すのは id・use・scene・text だけ (生成元は伏せる)。
件数を足すときは items.jsonl に行を足してから、このスクリプトを実行し、
annotate/dist/index.html と items.json を同じ Artifact に公開し直す。
付けた印は Artifact の db (コレクション labels) に残るので、公開し直しても消えない。

    python scripts/build_annotator.py data/items.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("items", nargs="+", help="items.jsonl (複数可。先に書いたものから順に並べる)")
    ap.add_argument("--out", default=str(ROOT / "annotate" / "dist"))
    args = ap.parse_args()

    tax = yaml.safe_load((ROOT / "src/iwakan/resources/taxonomy.yaml").read_text(encoding="utf-8"))
    tax_public = {
        "version": tax["version"],
        "severity": {str(k): v for k, v in tax["severity"].items()},
        "categories": [
            {k: c[k] for k in ("id", "name", "definition", "examples") if k in c}
            for c in tax["categories"] if c.get("enabled", True)
        ],
    }
    items, seen = [], set()
    for path in args.items:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] in seen:
                raise SystemExit(f"id が重複しています: {r['id']}")
            seen.add(r["id"])
            items.append({k: r[k] for k in ("id", "use", "scene", "text")})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tpl = (ROOT / "annotate" / "template.html").read_text(encoding="utf-8")
    tax_json = json.dumps(tax_public, ensure_ascii=False).replace("<", "\\u003c")
    (out / "index.html").write_text(tpl.replace("__TAXONOMY_JSON__", tax_json), encoding="utf-8")
    (out / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(items)} 件 → {out}")


if __name__ == "__main__":
    main()
