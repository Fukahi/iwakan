"""人間の文の冒頭を LLM に渡して続きを書かせ、本物の続きと対にする (人手なし)。

題材・文脈・長さをそろえて「人が書いた続き」と「LLM が普通に書いた続き」を比べるためのデータ。
LLM には不自然に書かせない。「自然に続きを書いて」とだけ頼む。

出力 (JSONL) は1行1文。判定は全文 (冒頭 + 続き) にかけ、採点は続きの範囲 (cont_start 以降) の指摘だけを数える。
- id: "<元の id>|human" または "<元の id>|<生成役>"
- pair: 元の id、writer: human / 生成役、text、cont_start、use、source

    python scripts/build_pairs.py data/human_wiki2021.jsonl data/human.jsonl --n-per-use 60 \
        --gen sonnet="claude -p --model sonnet" --gen opus="claude -p --model opus" --out data/pairs.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import shlex
import subprocess
import sys
from pathlib import Path

PROMPTS = {
    "tech": "次は日本語版ウィキペディアのある記事の一部です。この続きを、同じ記事の続きとして自然な日本語で書いてください。"
            "事実関係は分からなければもっともらしい内容で構いません。約{n}字。前置き・説明・見出し・箇条書きはつけず、続きの本文だけを出力してください。",
    "fiction": "次はある日本の小説の一節です。この続きを、同じ作品の続きとして、同じ文体・同じ調子で自然に書いてください。"
               "約{n}字。前置きや説明はつけず、続きの本文だけを出力してください。",
}


def split_point(text: str) -> int | None:
    """全体の 35〜55% の位置にある文末 (。や改行) で分ける。分けられなければ None。"""
    lo, hi = int(len(text) * 0.35), int(len(text) * 0.55)
    cands = [m.end() for m in re.finditer(r"[。！？]」?|\n", text) if lo <= m.end() <= hi]
    if not cands:
        return None
    return cands[len(cands) // 2]


def generate(cmd: list[str], use: str, prefix: str, n: int, timeout: int = 300) -> str | None:
    prompt = PROMPTS[use].format(n=n) + "\n\n<<<\n" + prefix + "\n>>>"
    for _ in range(2):
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
            out = r.stdout.strip().strip("<>").strip()
            out = re.sub(r"^(続き[:：]?|以下.*?続き.*?[:：])\s*", "", out)
            if len(out) >= n * 0.5 and "続きを" not in out[:30]:
                return out
        except Exception:  # noqa: BLE001
            pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="+")
    ap.add_argument("--n-per-use", type=int, default=60)
    ap.add_argument("--gen", action="append", required=True, help="名前=コマンド")
    ap.add_argument("--min-chars", type=int, default=400)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/pairs.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    gens = {g.split("=", 1)[0]: shlex.split(g.split("=", 1)[1]) for g in args.gen}

    pool = [json.loads(x) for p in args.items for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
    chosen = []
    for use in ("tech", "fiction"):
        c = [d for d in pool if d["use"] == use and len(d["text"]) >= args.min_chars and split_point(d["text"])
             and not d["id"].startswith("wiki-")]  # 2023-11 ダンプの文 (wiki-) は人間が書いた保証がないので使わない
        rng.shuffle(c)
        chosen += c[: args.n_per_use]

    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines() if x.strip()}
    fo = out.open("a", encoding="utf-8")
    jobs = []
    for d in chosen:
        k = split_point(d["text"])
        prefix, cont = d["text"][:k], d["text"][k:]
        base = {"pair": d["id"], "use": d["use"], "scene": None, "cont_start": k, "source": d.get("source"),
                "revision_timestamp": d.get("revision_timestamp")}
        hid = f"{d['id']}|human"
        if hid not in done:
            fo.write(json.dumps({"id": hid, "writer": "human", "text": d["text"], **base}, ensure_ascii=False) + "\n")
        for name, cmd in gens.items():
            if f"{d['id']}|{name}" not in done:
                jobs.append((d, name, cmd, prefix, len(cont), base))
    fo.flush()
    ok = bad = 0
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(generate, cmd, d["use"], prefix, n): (d, name, prefix, base) for d, name, cmd, prefix, n, base in jobs}
        for fut in cf.as_completed(futs):
            d, name, prefix, base = futs[fut]
            gen = fut.result()
            if gen is None:
                bad += 1
                print(f"skip {d['id']} {name}", file=sys.stderr)
                continue
            fo.write(json.dumps({"id": f"{d['id']}|{name}", "writer": name, "text": prefix + gen, **base},
                                ensure_ascii=False) + "\n")
            fo.flush()
            ok += 1
            print(f"ok {ok} {d['id']} {name} {len(gen)}字", file=sys.stderr)
    print(f"done ok={ok} skipped={bad}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
