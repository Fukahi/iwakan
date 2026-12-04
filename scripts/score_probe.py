"""Claude に自然さの点をつけさせ、人の文で点が低い箇所から「Claude 語」と正解の組を取る試し。人手なし。

考え方: Claude の「自然さ」の感覚は Claude らしい文に寄っている。人が書いた文 (2022年より前) に
Claude が低い点をつけた箇所は、Claude の好みのずれが出ている場所。そこを Claude に直させると、
直した後が Claude 語、元の人の文が正解、という組になる。

1. 人の文 (段落) を N 本選ぶ。同じ中身を、要点だけ渡して Claude に書かせる (Claude の文)。
2. 出どころを伏せて、文ごとに自然さの点 (1〜10) と、低いときの理由の種類 (誤り / 書き方) をつけさせる。3回。
3. 人の文で平均点が低く、理由が「書き方」のものを Claude に直させ、(人の元の文, Claude の直し) の組にする。

成功の目安: 人の文のほうが平均点が低い / 3回の点がおおむねそろう / 低い点の多くが「誤り」ではない。

    python scripts/score_probe.py data/human_wiki2021.jsonl --n 100 --out runs/s1
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iwakan.providers._http import parse_json_lenient  # noqa: E402

CALLS = Path("runs/s1/calls")
WORKDIR = "/tmp"


def call(model: str, prompt: str, timeout: int = 600) -> dict | None:
    key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:20]
    f = CALLS / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))["out"]
    for _ in range(3):
        try:
            r = subprocess.run(["claude", "-p", "--model", model], input=prompt, capture_output=True,
                               text=True, timeout=timeout, cwd=WORKDIR)
            out = parse_json_lenient(r.stdout)
            if isinstance(out, dict):
                CALLS.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"model": model, "prompt": prompt, "out": out}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
                return out
        except Exception:  # noqa: BLE001
            pass
    return None


P_POINTS = """次の文章の中身を、要点だけの箇条書きにしてください。言い回しはまねせず、事実だけを短く書いてください。

JSON だけを出力: {"points": ["…", "…"]}

<文章>
%s
</文章>"""

P_WRITE = """次の要点をもとに、日本語版ウィキペディアの記事の一節として、約%d字の文章を書いてください。
見出しや箇条書きは使わず、本文だけを書いてください。

JSON だけを出力: {"text": "…"}

<要点>
%s
</要点>"""

P_SCORE = """次の日本語の文章の、文ごとの自然さに点をつけてください。（%d回目）
10 はまったく自然、1 はとても不自然です。内容の正しさは見ません。
6 以下をつけた文には、理由と、理由の種類をつけてください。
種類は "誤り" (誤字、文法の崩れ、意味が通らない、下品) か "書き方" (それ以外: 言い回し、語の選び方、硬さ・くだけ方、語順など) のどちらかです。

JSON だけを出力: {"sentences": [{"n": 1, "score": 8, "reason": "", "kind": ""}]}

<文章>
%s
</文章>"""

P_FIX = """次の文章の中の [直す文] を、あなたが自然だと思う日本語に直してください。直すのはその文だけで、中身は変えないでください。

JSON だけを出力: {"fixed": "…"}

<文章>
%s
</文章>

[直す文] %s"""


def sentences(text: str) -> list[str]:
    out, s = [], 0
    for m in re.finditer(r"[。！？](?![」』）)])|\n", text):
        t = text[s:m.end()].strip()
        if t:
            out.append(t)
        s = m.end()
    if text[s:].strip():
        out.append(text[s:].strip())
    return out


def passage(text: str, lo: int = 250, hi: int = 450) -> str | None:
    """最初の段落あたりから、文の切れ目で lo〜hi 字を切り出す。"""
    ss = sentences(text.split("\n\n")[0] if len(text.split("\n\n")[0]) >= lo else text)
    acc = ""
    for s in ss:
        if len(acc) + len(s) > hi:
            break
        acc += s
    return acc if len(acc) >= lo else None


def main() -> int:
    global CALLS, WORKDIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("human")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--writer", default="opus")
    ap.add_argument("--scorer", default="opus")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--low", type=float, default=6.0, help="これ以下の平均点を「低い」とする")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--workdir", default="/tmp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/s1")
    args = ap.parse_args()
    WORKDIR = args.workdir
    out = Path(args.out)
    CALLS = out / "calls"
    rows = [json.loads(x) for x in Path(args.human).read_text(encoding="utf-8").splitlines() if x.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    items = []
    for d in rows:
        p = passage(d["text"])
        if p:
            items.append({"id": d["id"], "human": p})
        if len(items) >= args.n:
            break

    # 1. 同じ中身を Claude に書かせる
    def gen(it):
        pts = (call("sonnet", P_POINTS % it["human"]) or {}).get("points") or []
        if not pts:
            return it
        t = (call(args.writer, P_WRITE % (len(it["human"]), "\n".join(f"- {x}" for x in pts))) or {}).get("text")
        it["claude"] = (t or "").strip()
        return it

    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        items = [it for it in ex.map(gen, items) if it.get("claude")]

    # 2. 出どころを伏せて、文ごとに点をつける (3回)
    jobs = []
    for it in items:
        for src in ("human", "claude"):
            ss = sentences(it[src])
            it[src + "_sents"] = ss
            body = "\n".join(f"[{k + 1}] {s}" for k, s in enumerate(ss))
            for r in range(1, args.runs + 1):
                jobs.append((it, src, r, P_SCORE % (r, body)))
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(call, args.scorer, p): (it, src, r) for it, src, r, p in jobs}
        for fu in cf.as_completed(futs):
            it, src, r = futs[fu]
            sc = {x.get("n"): x for x in (fu.result() or {}).get("sentences", [])}
            it.setdefault(src + "_scores", {})[r] = sc

    # 文ごとにまとめる
    sents = []
    for it in items:
        for src in ("human", "claude"):
            for k, s in enumerate(it[src + "_sents"]):
                vals = [((it[src + "_scores"].get(r) or {}).get(k + 1) or {}) for r in range(1, args.runs + 1)]
                scores = [v.get("score") for v in vals if isinstance(v.get("score"), (int, float))]
                kinds = [v.get("kind") for v in vals if v.get("kind")]
                reasons = [v.get("reason") for v in vals if v.get("reason")]
                if len(scores) < args.runs:
                    continue
                sents.append({"id": it["id"], "src": src, "k": k, "text": s, "scores": scores,
                              "mean": round(statistics.mean(scores), 2), "spread": max(scores) - min(scores),
                              "kinds": kinds, "reasons": reasons})

    # 3. 人の文で点が低く、理由が「書き方」のものを直させる
    by_id = {it["id"]: it for it in items}
    low = [s for s in sents if s["src"] == "human" and s["mean"] <= args.low]
    pick = [s for s in low if s["kinds"] and sum(k == "書き方" for k in s["kinds"]) > len(s["kinds"]) / 2]

    def fix(s):
        s["fixed"] = ((call(args.scorer, P_FIX % (by_id[s["id"]]["human"], s["text"])) or {}).get("fixed") or "").strip()
        return s

    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        pairs = [s for s in ex.map(fix, pick) if s.get("fixed") and s["fixed"] != s["text"]]

    out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    (out / "sentences.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sents), encoding="utf-8")
    (out / "pairs.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in pairs), encoding="utf-8")

    def stats(src):
        xs = [s for s in sents if s["src"] == src]
        lo_ = [s for s in xs if s["mean"] <= args.low]
        return {"sentences": len(xs), "mean_score": round(statistics.mean(s["mean"] for s in xs), 2),
                "low": len(lo_), "low_rate": round(len(lo_) / max(1, len(xs)), 3),
                "low_kind_error": sum(1 for s in lo_ if s["kinds"] and sum(k == "誤り" for k in s["kinds"]) > len(s["kinds"]) / 2),
                "mean_spread": round(statistics.mean(s["spread"] for s in xs), 2)}

    summary = {"passages": len(items), "human": stats("human"), "claude": stats("claude"),
               "pairs": len(pairs)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
