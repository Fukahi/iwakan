"""Gemini アプリ (チャット画面) で判定してもらうための、貼り付け用ファイルを作り、返ってきた答えを取り込む。

1. 作る: リプレイ用フォルダの *.prompt.json から、指示と回答例を1回だけ書き、本文を N 本ずつ並べたファイルを作る。
   同じ冒頭から書いた3本 (人間・Opus・Sonnet) は別のファイルに分け、書き手が分かる情報 (id など) は載せない。

    python scripts/gemini_app_batches.py make runs/p1/opus-0.3.0/replay data/eval_natural.jsonl \
        --per-file 30 --out gemini_app/natural

2. Gemini アプリ: 1ファイルずつ、新しいチャットに添付 (または貼り付け) して送る。返ってきた答えを
   gemini_app/natural/answers/batch-01.txt のように、同じ番号のファイルに保存する。

3. 取り込む: 答えを <key>.response.json に分けて書き出す。そのあと iwakan check で採点用の結果にする。

    python scripts/gemini_app_batches.py import gemini_app/natural --replay runs/p1/opus-0.3.0/replay \
        --out runs/p1/gemini-app/replay
    iwakan check data/eval_natural.jsonl --field text --context-field scene \
        --model replay:runs/p1/gemini-app/replay --prompt-version 0.3.0 --out runs/p1/gemini-app/r1.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iwakan.providers._http import parse_json_lenient  # noqa: E402

_LABEL = {"system": "指示", "user": "入力", "assistant": "回答"}


def body_of(user_msg: str) -> str:
    m = re.search(r"<本文>\n(.*)\n</本文>", user_msg, re.S)
    return m.group(1) if m else user_msg


def header(prompt: dict, n: int) -> str:
    msgs = prompt["messages"][:-1]  # 最後の入力 (判定する本文) を除いた、指示と回答例
    parts = ["# 日本語の校閲 (まとめて判定)",
             "下の「指示」と「回答例」に従って、このあとに並ぶ本文を1本ずつ別々に判定してください。"
             "本文どうしを比べたり、ほかの本文の判定に引きずられたりしないでください。"]
    parts += [f"### {_LABEL.get(m['role'], m['role'])}\n{m['content']}" for m in msgs]
    parts.append(
        "### 出力のしかた (まとめて判定するときの決まり)\n"
        f"このあとに {n} 本の本文があり、それぞれに key があります。本文1本につき1行、次の形の JSON を出力してください"
        " (JSON Lines)。全部で {n} 行です。前後に説明やコードブロックの記号を付けないでください。\n"
        '{"key": "<key>", "findings": [{"quote": "…", "category": "L3", "severity": 1, "reason": "…", '
        '"suggestion": "…", "confidence": 0.7}]}\n'
        "quote は本文から一字一句そのまま引用します。不自然な箇所がなければ findings は空の配列にします。".replace("{n}", str(n)))
    return "\n\n".join(parts)


def make(args) -> int:
    items = [json.loads(x) for x in Path(args.items).read_text(encoding="utf-8").splitlines() if x.strip()]
    by_body = {d["text"]: d for d in items}
    rows = []  # (key, pair, user_msg)
    first = None
    for p in sorted(Path(args.replay).glob("*.prompt.json")):
        pr = json.loads(p.read_text(encoding="utf-8"))
        user = pr["messages"][-1]["content"]
        body = body_of(user)
        d = by_body.get(body)
        if d is None:  # 長い文は iwakan が分けて判定するので、分けた一部として探す
            part = body.strip()
            d = next((x for x in items if part and part in x["text"]), None)
        if d is None:
            continue
        first = first or pr
        rows.append((p.name.removesuffix(".prompt.json"), d.get("pair") or d["id"], user))
    seen = {body_of(json.loads((Path(args.replay) / f"{k}.prompt.json").read_text(encoding="utf-8"))["messages"][-1]["content"]).strip() for k, _, _ in rows}
    missing = sum(1 for d in items if not any(b and b in d["text"] for b in seen))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    nfiles = -(-len(rows) // args.per_file)
    batches: list[list] = [[] for _ in range(nfiles)]
    pairs_in: list[set] = [set() for _ in range(nfiles)]
    for r in rows:  # 同じ冒頭の3本が同じファイルに入らないように、空きの多いファイルへ順に入れる
        cands = sorted(range(nfiles), key=lambda i: (r[1] in pairs_in[i], len(batches[i])))
        i = cands[0]
        batches[i].append(r)
        pairs_in[i].add(r[1])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers").mkdir(exist_ok=True)
    keymap = {}
    for bi, b in enumerate(batches, 1):
        parts = [header(first, len(b)), "---\n# 判定する本文"]
        for k, _, user in b:
            parts.append(f"## key: {k}\n{user}")
            keymap[k] = bi
        parts.append(f"---\n以上 {len(b)} 本です。決まりどおり {len(b)} 行の JSON Lines で答えてください。")
        (out / f"batch-{bi:02d}.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    (out / "keys.json").write_text(json.dumps(keymap, indent=1), encoding="utf-8")
    print(f"{len(rows)} 本 → {nfiles} ファイル ({out}/batch-XX.md)。対応する本文が見つからなかった項目: {missing}", file=sys.stderr)
    return 0


def parse_answers(text: str) -> dict[str, dict]:
    """1行1 JSON を基本に、コードブロックや改行入りの JSON も拾う。"""
    text = re.sub(r"```(?:json|jsonl)?", "", text)
    got = {}
    dec = json.JSONDecoder()
    i = 0
    while True:
        j = text.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(text, j)
        except json.JSONDecodeError:
            try:
                obj = parse_json_lenient(text[j:text.find("\n", j) if text.find("\n", j) > 0 else None])
                end = text.find("\n", j) if text.find("\n", j) > 0 else len(text)
            except Exception:  # noqa: BLE001
                i = j + 1
                continue
        if isinstance(obj, dict) and "key" in obj:
            got[str(obj["key"]).strip()] = {"findings": obj.get("findings") or []}
            i = end
        else:
            i = j + 1
    return got


def do_import(args) -> int:
    src = Path(args.dir)
    keymap = json.loads((src / "keys.json").read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    got: dict[str, dict] = {}
    for f in sorted((src / "answers").glob("*")):
        got.update(parse_answers(f.read_text(encoding="utf-8")))
    per_batch = defaultdict(lambda: [0, 0])
    for k, bi in keymap.items():
        per_batch[bi][1] += 1
        shutil.copy(Path(args.replay) / f"{k}.prompt.json", out / f"{k}.prompt.json")
        if k in got:
            per_batch[bi][0] += 1
            (out / f"{k}.response.json").write_text(json.dumps(got[k], ensure_ascii=False, indent=1), encoding="utf-8")
    for bi in sorted(per_batch):
        ok, n = per_batch[bi]
        mark = "" if ok == n else "  ← 足りない"
        print(f"batch-{bi:02d}: {ok}/{n}{mark}", file=sys.stderr)
    unknown = set(got) - set(keymap)
    if unknown:
        print(f"知らない key: {len(unknown)} 件 (例: {sorted(unknown)[:3]})", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("replay")
    m.add_argument("items")
    m.add_argument("--per-file", type=int, default=30)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", default="gemini_app/natural")
    i = sub.add_parser("import")
    i.add_argument("dir")
    i.add_argument("--replay", required=True)
    i.add_argument("--out", required=True)
    args = ap.parse_args()
    return make(args) if args.cmd == "make" else do_import(args)


if __name__ == "__main__":
    raise SystemExit(main())
