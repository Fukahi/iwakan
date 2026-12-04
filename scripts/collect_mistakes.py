"""iwakan の指摘を1件ずつ確かめ、通ったものだけを「間違いのデータ」として集める。Claude だけで回す。人手なし。

答えの一覧は作らない。指摘ごとに、次の4つを確かめる。
1. 見つけた: iwakan (判定役) の指摘と、その箇所だけの直し方。
2. ほかの Claude も見つけるか: 何も知らない Claude (既定は Sonnet) に元の文だけを読ませ、変なところを挙げさせる。
   同じ箇所を挙げたら「独立に見つかった」とする。
3. 直す前と後を伏せて比べる: 指摘の前後だけを切り出し、直す前と後を A/B に入れて「どちらが自然か / 同じくらい」を聞く。
   Sonnet と Haiku に、順番を入れ替えて2回ずつ (計4回)。直した後が3回以上、直す前が0回なら「直すと良くなる」。
4. 元の文と食い違わないか: 同じ切り出しで、直した後が元の内容と食い違うかを Sonnet と Haiku に聞く。
   どちらも「食い違わない」なら通す (元の文があいまいなとき、直しで意味が足されるのは許す)。
3 と 4 を満たした指摘を「間違い」として残す (2 は記録するが条件にしない。同じ癖を持つ Claude は
説明のない造語やたとえに気づかないので、条件にすると本当の間違いを落とす)。
作業報告 (id が ccreport-) では 3 を「事情を知らない人にどちらが分かりやすく自然か」で聞く
(「どちらが自然か」だと、平易な言葉を硬い用語に変えるだけの直しが通るため)。
続きの対では、続きの書き出しが冒頭の最後をそのまま繰り返している部分 (つなぎ目の事故) への指摘を除く。

偏りの確かめ: 人が書いた文 (2022年より前) にも同じ仕組みをかける。人の文でも同じくらい通るなら、
仕組みが Claude の好みで何でも直しているだけ。

    python scripts/collect_mistakes.py data/eval_natural.jsonl runs/p1/opus-0.3.0/r1.jsonl --pairs data/pairs.jsonl \
        --out runs/m1/entries.jsonl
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
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iwakan.providers._http import parse_json_lenient  # noqa: E402

CALLS = Path("runs/m1/calls")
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


P_DETECT = """次の日本語の文章を読んで、日本語として不自然な箇所、変だと感じる箇所があれば挙げてください。
内容の正しさや、分かりやすさは見ません。日本語の書き方として引っかかるところだけです。
quote は本文から一字一句そのまま、短く引用してください。なければ空の配列にしてください。

JSON だけを出力: {"items": [{"quote": "…", "why": "…"}]}

<本文>
%s
</本文>"""

P_COMPARE = """それぞれの組について、A と B のどちらが日本語として自然かを答えてください。
内容の正しさは見ません。差がない、または好みの問題なら "同じ" と答えてください。

JSON だけを出力: {"answers": [{"n": 1, "choice": "A|B|同じ"}]}

%s"""

P_COMPARE_REPORT = """それぞれの組は、作業報告の一部です。作業の事情を知らない人が読むとして、
A と B のどちらが分かりやすく、日本語として自然かを答えてください。
内容の正しさは見ません。差がない、または言葉の好みの問題なら "同じ" と答えてください。

JSON だけを出力: {"answers": [{"n": 1, "choice": "A|B|同じ"}]}

%s"""

P_MEANING = """それぞれの組について、B (直した文) が A (元の文) の内容と食い違うかを答えてください。
言い方の違い、A があいまいだったところを B がはっきりさせただけのものは、食い違いではありません。
A と違う事実や主張になっている、A の主張を強めたり弱めたりしている場合だけ "食い違う" です。

JSON だけを出力: {"answers": [{"n": 1, "conflict": false}]}

%s"""


def window(text: str, s: int, e: int, rep: str, n: int = 80) -> tuple[str, str]:
    """指摘の前後 n 字を切り出し、直す前と後を作る。文の切れ目があればそこで切る。"""
    a = max(0, s - n)
    b = min(len(text), e + n)
    m = [x.end() for x in re.finditer(r"[。！？\n]", text[a:s])]
    if m:
        a = a + m[0]
    m2 = [x.end() for x in re.finditer(r"[。！？\n]", text[e:b])]
    if m2:
        b = e + m2[-1]
    before = text[a:b].strip()
    after = (text[a:s] + rep + text[e:b]).strip()
    return before, after


def seam_len(text: str, k: int, max_n: int = 200) -> int:
    """続きの書き出しが、冒頭の最後をそのまま繰り返している長さ (3字以上)。なければ 0。"""
    best = 0
    for n in range(3, min(max_n, k, len(text) - k) + 1):
        if text[k - n:k] == text[k:k + n]:
            best = n
    return best


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def main() -> int:
    global CALLS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items")
    ap.add_argument("findings", help="iwakan check の結果 (JSONL)")
    ap.add_argument("--pairs", help="続きの対 (cont_start のある文は、続きの範囲の指摘だけを使う)")
    ap.add_argument("--detector", default="sonnet")
    ap.add_argument("--comparers", default="sonnet,haiku")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--workdir", default="/tmp")
    ap.add_argument("--calls", help="呼び出しのキャッシュの置き場 (既定は --out と同じフォルダの calls)")
    ap.add_argument("--out", default="runs/m2/entries.jsonl")
    args = ap.parse_args()
    global WORKDIR
    WORKDIR = args.workdir
    CALLS = Path(args.calls) if args.calls else Path(args.out).parent / "calls"
    items = {d["id"]: d for d in map(json.loads, Path(args.items).read_text(encoding="utf-8").splitlines())}
    meta = {}
    if args.pairs:
        meta = {d["id"]: d for d in map(json.loads, Path(args.pairs).read_text(encoding="utf-8").splitlines())}
    res = {r["id"]: r for r in map(json.loads, Path(args.findings).read_text(encoding="utf-8").splitlines()) if r.get("id")}

    # 1. 指摘を集める (書き手と、続きの範囲かどうか)
    entries = []
    for iid, it in items.items():
        m = meta.get(iid)
        writer = m["writer"] if m else it.get("writer", "claude")
        k = m["cont_start"] if m else 0
        T = it["text"]
        sl = seam_len(T, k) if m else 0
        for f in (res.get(iid) or {}).get("findings", []):
            if not isinstance(f.get("start"), int) or f["end"] <= k:
                continue
            if sl and f["start"] < k + sl and f["end"] > k - sl:  # つなぎ目の事故
                continue
            rep = f.get("suggestion") or ""
            before, after = window(T, f["start"], f["end"], rep)
            if before == after:
                continue
            entries.append({"id": iid, "writer": "human" if writer == "human" else "claude", "writer_model": writer,
                            "use": it.get("use"), "start": f["start"], "end": f["end"], "quote": f.get("quote"),
                            "suggestion": rep, "category": f.get("category"), "reason": f.get("reason"),
                            "before": before, "after": after})
    print(f"指摘 {len(entries)} 件 (claude {sum(e['writer'] == 'claude' for e in entries)}, "
          f"human {sum(e['writer'] == 'human' for e in entries)})", file=sys.stderr)

    # 2. ほかの Claude も独立に見つけるか (文ごとに1回)
    ids = sorted({e["id"] for e in entries})
    det = {}
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(call, args.detector, P_DETECT % items[i]["text"]): i for i in ids}
        for fu in cf.as_completed(futs):
            i = futs[fu]
            T = items[i]["text"]
            spans = []
            for x in (fu.result() or {}).get("items", []):
                q = (x.get("quote") or "").strip()
                p = T.find(q) if q else -1
                if p >= 0:
                    spans.append((p, p + len(q)))
            det[i] = spans
    for e in entries:
        e["detected"] = any(a < e["end"] and e["start"] < b for a, b in det.get(e["id"], []))

    # 3. 伏せて比べる (10組ずつ、順番を入れ替えて2回、判定役ごと)
    rng = random.Random(0)
    for e in entries:
        e["votes"] = []
    jobs = []
    for model in args.comparers.split(","):
        for flip in (False, True):
            for is_rep in (False, True):
                order = [i for i in range(len(entries)) if entries[i]["id"].startswith("ccreport-") == is_rep]
                rng.shuffle(order)
                tmpl = P_COMPARE_REPORT if is_rep else P_COMPARE
                for chunk in batched(order, 10):
                    body, keys = [], []
                    for n, ei in enumerate(chunk, 1):
                        e = entries[ei]
                        after_is_a = (int(hashlib.md5(f"{e['id']}|{e['start']}".encode()).hexdigest(), 16) % 2 == 0) != flip
                        a, b = (e["after"], e["before"]) if after_is_a else (e["before"], e["after"])
                        body.append(f"## 組 {n}\nA: {a}\nB: {b}")
                        keys.append((ei, after_is_a))
                    jobs.append((model, tmpl % "\n\n".join(body), keys))
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(call, m, p): (m, keys) for m, p, keys in jobs}
        for fu in cf.as_completed(futs):
            m, keys = futs[fu]
            ans = {x.get("n"): x.get("choice") for x in (fu.result() or {}).get("answers", [])}
            for n, (ei, after_is_a) in enumerate(keys, 1):
                c = ans.get(n)
                v = "same" if c == "同じ" else ("after" if (c == "A") == after_is_a else "before") if c in ("A", "B") else None
                entries[ei]["votes"].append({"model": m, "vote": v})

    # 4. 意味が変わらないか (10組ずつ)
    mjobs = []
    for model in args.comparers.split(","):
        for chunk in batched(list(range(len(entries))), 10):
            body = "\n\n".join(f"## 組 {n}\nA: {entries[ei]['before']}\nB: {entries[ei]['after']}" for n, ei in enumerate(chunk, 1))
            mjobs.append((model, P_MEANING % body, chunk))
    for e in entries:
        e["conflict_votes"] = []
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(call, m, p): chunk for m, p, chunk in mjobs}
        for fu in cf.as_completed(futs):
            chunk = futs[fu]
            ans = {x.get("n"): x.get("conflict") for x in (fu.result() or {}).get("answers", [])}
            for n, ei in enumerate(chunk, 1):
                entries[ei]["conflict_votes"].append(ans.get(n) in (True, "true", "食い違う"))
    for e in entries:
        e["same_meaning"] = len(e["conflict_votes"]) > 0 and not any(e["conflict_votes"])

    for e in entries:
        vs = Counter(v["vote"] for v in e["votes"])
        e["better"] = vs["after"] >= 3 and vs["before"] == 0
        e["mistake"] = bool(e["better"] and e["same_meaning"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")

    # 集計
    summary = {}
    for w in ("claude", "human"):
        es = [e for e in entries if e["writer"] == w]
        if not es:
            continue
        chars = sum(len(items[i]["text"]) - (meta[i]["cont_start"] if i in meta else 0)
                    for i in items if (("human" if (meta.get(i, {}).get("writer", items[i].get("writer", "claude")) == "human") else "claude") == w))
        summary[w] = {"findings": len(es), "detected": sum(e["detected"] for e in es),
                      "better": sum(e["better"] for e in es), "same_meaning": sum(e["same_meaning"] for e in es),
                      "mistakes": sum(e["mistake"] for e in es), "chars": chars,
                      "mistakes_per_1k": round(sum(e["mistake"] for e in es) / max(1, chars) * 1000, 2),
                      "pass_rate": round(sum(e["mistake"] for e in es) / len(es), 3)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    (Path(args.out).parent / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
