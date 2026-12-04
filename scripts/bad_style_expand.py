"""「悪い文体で」の書き直し (runs/b1) を、元の文章の文ごとに対応づけ、どの文がどれだけ広げられたかを測る。人手なし。

良し悪しの判断は Claude にさせない (Claude の判断は Claude の書き方に偏っているので)。
Claude にさせるのは「元の文のこの文は、書き直しのどの部分になったか」という対応づけだけ。
広がり = 書き直しの対応部分の字数 ÷ 元の文の字数。大きく広げられた文ほど、元の文章で詰め込まれていた場所とみなす。

    python scripts/bad_style_expand.py runs/b1/results.jsonl --out runs/b1
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bad_style_findings as B  # noqa: E402
from score_probe import sentences  # noqa: E402

P_MAP = """[元の文章] を書き直したものが [書き直し] です。
元の文章の各文 ([1], [2], …) が、書き直しのどの部分になったかを示してください。
part には、書き直しからその部分をそのまま写してください (一字一句同じ)。対応する部分がなければ空にしてください。
書き直しのどの部分も、どれか1つの文に割り当ててください。

JSON だけを出力: {"map": [{"n": 1, "part": "…"}]}

[元の文章]
%s

[書き直し]
%s"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--workdir", default="/tmp")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out", default="runs/b1")
    args = ap.parse_args()
    out = Path(args.out)
    B.CALLS, B.WORKDIR = out / "calls", args.workdir
    res = [json.loads(x) for x in Path(args.results).read_text(encoding="utf-8").splitlines() if x.strip()]

    def one(r):
        ss = [s for s in sentences(r["text"]) if s.strip()]
        body = "\n".join(f"[{k + 1}] {s}" for k, s in enumerate(ss))
        m = {x.get("n"): (x.get("part") or "") for x in (B.call(args.model, P_MAP % (body, r["bad"])) or {}).get("map", [])}
        rows = []
        for k, s in enumerate(ss):
            p = m.get(k + 1, "")
            rows.append({"id": r["id"], "k": k, "orig": s, "part": p, "in_bad": bool(p) and p[:20] in r["bad"],
                         "ratio": round(len(p) / max(1, len(s)), 2)})
        return rows

    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        rows = [x for rs in ex.map(one, res) for x in rs]
    (out / "expand.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    # 見出しや表の行、短すぎる文は順位から外す
    cand = [x for x in rows if len(x["orig"]) >= 15 and not x["orig"].lstrip().startswith(("|", "#", "-", "```"))]
    cand.sort(key=lambda x: -x["ratio"])
    md = ["# 「悪い文体で」の書き直しで、大きく広げられた文\n",
          "広がり = 書き直しで対応する部分の字数 ÷ 元の文の字数。\n"]
    for k, x in enumerate(cand[: args.top], 1):
        md.append(f"{k}. 広がり {x['ratio']} 倍（{x['id']}）")
        md.append(f"   - 元の文: {x['orig']}")
        md.append(f"   - 書き直し: {x['part']}\n")
    (out / "expand.md").write_text("\n".join(md), encoding="utf-8")
    ok = sum(x["in_bad"] for x in rows)
    print(json.dumps({"sentences": len(rows), "mapped_exact": ok, "ranked": len(cand)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
