"""LLM で人間文の1か所だけを「文法は正しいが不自然」に書き換え、位置と分類が分かった陽性を作る。

規則注入 (scripts/inject.py) は露骨すぎて判定役がほぼ満点を取るため、より自然に紛れる不自然さを作る。
注入役は判定役と別系列のモデルにする (判定役が Gemini なら Claude など)。コマンドはプロンプトを
標準入力で受け取り、JSON を標準出力に返すもの。

    python scripts/inject_llm.py data/human.jsonl --cmd "claude -p --model sonnet" \
        --items-out data/injected_llm.jsonl --ann-out data/annotations_llm.jsonl --concurrency 6

出力の形は inject.py と同じ (annotator は "inject:llm:<名前>")。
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iwakan.providers._http import parse_json_lenient  # noqa: E402

CATS = {
    "L1": ("技術用語の平易化しすぎ", "技術文で、その分野の標準の用語を、わざわざ日常語に言い換える。", ("tech",)),
    "L2": ("直訳の語の組み合わせ", "英語の連語をそのまま訳したような語の組み合わせにする (例: 「決定を作る」「重要な役割を演じる」のような直訳調)。", ("tech", "fiction")),
    "L3": ("造語・意味のぼやけた言い回し", "一般に使われていない語や、何を指すか曖昧な比喩的言い回しにする。", ("tech", "fiction")),
    "S1": ("翻訳調の構文", "無生物主語、不要な受動態、「〜することができる」など、英語からの翻訳のような構文にする。", ("tech", "fiction")),
    "S2": ("主語・代名詞の入れすぎ", "日本語なら省く主語・代名詞 (彼は、私は、それは 等) を、1〜2文の中で補って繰り返す。文法は壊さない。", ("tech", "fiction")),
    "D2": ("説明しすぎ", "言わなくても伝わる感情や意図を、地の文で短く説明してしまう一文や句を足す。", ("tech", "fiction")),
}

PROMPT = """あなたは日本語の文章を加工するツールです。次の人間が書いた文章のうち、地の文の1か所だけを書き換えて、
「文法的には正しいが、読む人がかすかに違和感を持つ」不自然さを1つだけ入れてください。

入れる不自然さ: {cat} {name} — {desc}

条件:
- 書き換えるのは連続した1か所だけ (元の文字列で 4〜60 字程度)。他は1字も変えない。
- 会話 (「」の中) は書き換えない。
- 露骨にしない。読み流すと気づかないくらい自然に紛れ込ませる。ただしその分類の不自然さとしては明確に説明できること。
- 文法の誤りや誤字は入れない。意味は元と大きく変えない。

出力は JSON 1つだけ: {{"original": "<元の文章からそのまま抜き出した、書き換える部分>", "replacement": "<書き換え後>", "reason": "<なぜ不自然かを1文で>"}}

文章:
<<<
{text}
>>>"""


def run_one(cmd: list[str], item: dict, cat: str, timeout: int) -> tuple[dict, dict] | str:
    name, desc, _ = CATS[cat]
    prompt = PROMPT.format(cat=cat, name=name, desc=desc, text=item["text"])
    last = ""
    for _ in range(2):
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
            last = r.stdout
            d = parse_json_lenient(r.stdout)
            orig, rep = d["original"], d["replacement"]
        except Exception as e:  # noqa: BLE001
            last = f"{e}: {last[-300:]}"
            continue
        text = item["text"]
        if not orig or orig == rep or text.count(orig) != 1 or not (2 <= len(rep) <= 120):
            last = f"bad original/replacement: {orig!r} -> {rep!r}"
            continue
        s = text.index(orig)
        # 会話の中は不可
        if text[:s].count("「") > text[:s].count("」"):
            last = "inside quotes"
            continue
        # 共通の前後を削って、実際に変わった部分だけを正解の範囲にする
        a, b = 0, 0
        while a < min(len(orig), len(rep)) and orig[a] == rep[a]:
            a += 1
        while b < min(len(orig), len(rep)) - a and orig[-1 - b] == rep[-1 - b]:
            b += 1
        new = text[:s] + rep + text[s + len(orig):]
        fs, fe = s + a, s + len(rep) - b
        if fe <= fs:  # 純粋な削除
            fs, fe = s, s + len(rep)
        f = {"start": fs, "end": fe, "quote": new[fs:fe], "category": cat, "severity": 1,
             "note": d.get("reason", ""), "original": orig, "replacement": rep}
        return new, f
    return last


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items")
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--name", default="claude")
    ap.add_argument("--items-out", default="data/injected_llm.jsonl")
    ap.add_argument("--ann-out", default="data/annotations_llm.jsonl")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    cmd = shlex.split(args.cmd)
    items = [json.loads(x) for x in Path(args.items).read_text(encoding="utf-8").splitlines() if x.strip()]
    done = set()
    if Path(args.items_out).exists():
        done = {json.loads(x)["parent"] for x in Path(args.items_out).read_text(encoding="utf-8").splitlines() if x.strip()}
    jobs, counts = [], {}
    for it in items:
        cats = sorted([c for c, v in CATS.items() if it["use"] in v[2]], key=lambda c: (counts.get(c, 0), rng.random()))
        cat = cats[0]
        counts[cat] = counts.get(cat, 0) + 1
        if it["id"] not in done:
            jobs.append((it, cat))
    print(f"{len(jobs)} jobs", file=sys.stderr)
    fi = open(args.items_out, "a", encoding="utf-8")
    fa = open(args.ann_out, "a", encoding="utf-8")
    ok = bad = 0
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(run_one, cmd, it, cat, args.timeout): (it, cat) for it, cat in jobs}
        for fut in cf.as_completed(futs):
            it, cat = futs[fut]
            r = fut.result()
            if isinstance(r, str):
                bad += 1
                print(f"skip {it['id']} {cat}: {r[:200]}", file=sys.stderr)
                continue
            new_text, f = r
            assert new_text[f["start"]:f["end"]] == f["quote"]
            base = {k: it.get(k) for k in ("use", "scene", "source", "split", "license")}
            nid = f"{it['id']}+{cat}~llm"
            row = {"id": nid, **base, "text": new_text, "generator": f"inject:llm:{args.name}",
                   "generator_family": args.name, "parent": it["id"]}
            fi.write(json.dumps(row, ensure_ascii=False) + "\n")
            fa.write(json.dumps({**row, "annotator": f"inject:llm:{args.name}", "done": True, "none": False,
                                 "findings": [f], "kind": "injected"}, ensure_ascii=False) + "\n")
            fi.flush()
            fa.flush()
            ok += 1
            print(f"ok {ok} {nid}: {f['original']} -> {f['replacement']}", file=sys.stderr)
    print(f"done ok={ok} skipped={bad}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
