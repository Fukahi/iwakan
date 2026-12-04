"""LLM 注入が本当に元の文より不自然かを、順序を入れ替えた2回の A/B 比較で確かめる。

判定役 (iwakan) とは別の問いで、別のモデルに聞く。元の文が2回とも「より自然」と選ばれた注入だけを
有効 (valid: true) にする。無効な注入は「見落とし」として数えると判定役に不当なので、eval.py で除外する。

    python scripts/validate_injections.py data/annotations_llm.jsonl --cmd "claude -p --model opus"
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import shlex
import subprocess
from pathlib import Path

PROMPT = """次の2つの日本語の一節は、1か所だけが違います。日本語を母語とする書き手が書く文として、より自然なのはどちらですか。
内容の正しさではなく、日本語としての自然さだけで選んでください。差がほとんどなければ same と答えてください。

A:
{a}

B:
{b}

答えは A / B / same のどれか1語だけ。"""


def context(text: str, s: int, e: int, width: int = 60) -> str:
    a, b = max(0, s - width), min(len(text), e + width)
    return text[a:b]


def ask(cmd, a, b, timeout=300) -> str:
    for _ in range(2):
        try:
            r = subprocess.run(cmd, input=PROMPT.format(a=a, b=b), capture_output=True, text=True, timeout=timeout)
            m = re.search(r"\b(A|B|same)\b", r.stdout.strip())
            if m:
                return m.group(1)
        except Exception:  # noqa: BLE001
            pass
    return "error"


def check(cmd, ann) -> dict:
    f = ann["findings"][0]
    new = ann["text"]
    # 元の文を復元する: replacement を original に戻す
    rs = new.find(f["replacement"], max(0, f["start"] - len(f["replacement"])))
    if rs < 0:
        return {"valid": False, "votes": ["no_replacement"]}
    old = new[:rs] + f["original"] + new[rs + len(f["replacement"]):]
    c_new = context(new, rs, rs + len(f["replacement"]))
    c_old = context(old, rs, rs + len(f["original"]))
    v1 = ask(cmd, c_old, c_new)  # 元が A
    v2 = ask(cmd, c_new, c_old)  # 元が B
    valid = v1 == "A" and v2 == "B"
    return {"valid": valid, "votes": [v1, v2]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations")
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--name", default="claude-opus")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    cmd = shlex.split(args.cmd)
    p = Path(args.annotations)
    anns = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    todo = [a for a in anns if a.get("kind") == "injected" and "validation" not in a]
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        for a, res in zip(todo, ex.map(lambda a: check(cmd, a), todo)):
            a["validation"] = {**res, "by": args.name}
            print(a["id"], res, flush=True)
    p.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in anns), encoding="utf-8")
    n = sum(1 for a in anns if a.get("validation", {}).get("valid"))
    print(f"valid {n}/{len(todo)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
