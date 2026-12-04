"""Claude に「あなたが悪いと思う文体で書き直して」と頼み、元の文章と比べて指摘を作る試し。人手なし。

考え方: Claude は普段、説明を削って詰め込んだ文を「良い」と感じている。逆の文体を頼むと、
削っていた説明が出てくる。書き直しで足された情報がある場所は、元の文章で説明が足りなかった場所。

1. 文章を Opus に「あなたが悪いと思う文体で書き直して」と頼む (頼み方はこれだけ)。
2. Opus に元の文章と書き直しを並べて見せ、書き直しで足されたものを、元の文章の場所ごとに挙げさせる。
   足されたものの種類: 情報 (元の文章のどこにもない情報) / 繰り返し / 飾り / 言い換え。
3. 「情報」のものについて、Sonnet と Haiku に「元の文章のどこかに書いてあるか」を聞く。
   2つとも「書いていない」と答えたものだけを指摘にする。

    python scripts/bad_style_findings.py REPORTS.jsonl --n 20 --out runs/b1
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iwakan.providers._http import parse_json_lenient  # noqa: E402

CALLS = Path("runs/b1/calls")
WORKDIR = "/tmp"


def call_raw(model: str, prompt: str, timeout: int = 900) -> str | None:
    key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:20]
    f = CALLS / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))["out"]
    for _ in range(3):
        try:
            r = subprocess.run(["claude", "-p", "--model", model], input=prompt, capture_output=True,
                               text=True, timeout=timeout, cwd=WORKDIR)
            if r.returncode == 0 and r.stdout.strip():
                CALLS.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"model": model, "prompt": prompt, "out": r.stdout}, ensure_ascii=False,
                                        indent=1), encoding="utf-8")
                return r.stdout
        except Exception:  # noqa: BLE001
            pass
    return None


def call(model: str, prompt: str) -> dict | None:
    s = call_raw(model, prompt)
    out = parse_json_lenient(s) if s else None
    return out if isinstance(out, dict) else None


P_BAD = """次の文章を、あなたが悪いと思う文体で書き直してください。書き直した文章だけを出力してください。

%s"""

P_ALIGN = """[元の文章] と、それを書き直した [書き直し] があります。
書き直しで足されたものを、元の文章の場所ごとに挙げてください。

各項目について:
- quote: 足されたものに対応する、元の文章の部分。元の文章からそのまま写してください (一字一句同じ、短めに)。
- rewrite_quote: 書き直しの中で、足された部分。書き直しからそのまま写してください。
- added: 何が足されたかを一文で。
- kind: 次のどれか。
  - "情報": 元の文章のどこにも書いていない情報 (言葉の意味、誰がしたか、数字が何を表すか、理由、途中の段取り、結論など)
  - "繰り返し": 元の文章に書いてあることの言い直し
  - "飾り": 見出し、絵文字、区切り線、呼びかけなど、情報のないもの
  - "言い換え": 同じ中身を別の言葉にしただけ

JSON だけを出力: {"items": [{"quote": "…", "rewrite_quote": "…", "added": "…", "kind": "情報"}]}

[元の文章]
%s

[書き直し]
%s"""

P_PRESENT = """次の [文章] に、[情報] は書いてありますか。はっきり書いてあるか、読めばすぐ分かる形で書いてあれば true です。

JSON だけを出力: {"present": true}

[文章]
%s

[情報]
%s"""


def locate(text: str, q: str) -> list[int] | None:
    if not q:
        return None
    i = text.find(q)
    if i < 0:
        q2 = re.sub(r"\s+", "", q)
        for n in (len(q2), 30, 15):
            i = text.find(q2[:n]) if q2[:n] else -1
            if i >= 0:
                return [i, i + n]
        return None
    return [i, i + len(q)]


def main() -> int:
    global CALLS, WORKDIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--before", default="2026-12-04T17:47", help="これより前に書かれた文章だけを使う (悪い文体で書いたものを除く)")
    ap.add_argument("--writer", default="opus")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--workdir", default="/tmp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rewrite-only", action="store_true", help="書き直しだけをする (対応づけは scripts/bad_style_expand.py)")
    ap.add_argument("--out", default="runs/b1")
    args = ap.parse_args()
    WORKDIR = args.workdir
    out = Path(args.out)
    CALLS = out / "calls"
    rows = [json.loads(x) for x in Path(args.reports).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if not r.get("timestamp") or r["timestamp"] < args.before]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]

    def one(r):
        T = r["text"]
        bad = (call_raw(args.writer, P_BAD % T) or "").strip()
        r2 = {"id": r["id"], "genre": r.get("genre"), "text": T, "bad": bad, "items": []}
        if not bad or args.rewrite_only:
            return r2
        items = (call(args.writer, P_ALIGN % (T, bad)) or {}).get("items") or []
        for it in items:
            it["span"] = locate(T, it.get("quote", ""))
            if it.get("kind") == "情報":
                v = [((call(m, P_PRESENT % (T, it.get("added", ""))) or {}).get("present")) for m in ("sonnet", "haiku")]
                it["present"] = v
                it["finding"] = bool(it["span"]) and all(x is False for x in v)
            else:
                it["finding"] = False
            r2["items"].append(it)
        return r2

    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        res = list(ex.map(one, rows))

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res), encoding="utf-8")
    from collections import Counter
    kinds = Counter(it.get("kind") for r in res for it in r["items"])
    nf = sum(it["finding"] for r in res for it in r["items"])
    summary = {"texts": len(res), "rewritten": sum(1 for r in res if r["bad"]),
               "chars_original": sum(len(r["text"]) for r in res), "chars_bad": sum(len(r["bad"]) for r in res),
               "items_by_kind": dict(kinds), "findings": nf}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    # 人が読む一覧
    md = ["# 「悪い文体で」の書き直しから作った指摘\n"]
    for r in res:
        fs = [it for it in r["items"] if it["finding"]]
        md.append(f"## {r['id']}（{len(r['text'])}字 → 書き直し {len(r['bad'])}字、指摘 {len(fs)}件）\n")
        md.append("元の文章の書き出し: " + r["text"][:80].replace("\n", " ") + "…\n")
        for k, it in enumerate(fs, 1):
            md.append(f"{k}. 元の文章の「{it['quote']}」")
            md.append(f"   - 足りなかったもの: {it['added']}")
            md.append(f"   - 書き直しではこう書いていた: 「{it.get('rewrite_quote', '')}」\n")
    (out / "findings.md").write_text("\n".join(md), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
