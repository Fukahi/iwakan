"""Claude Code のセッション記録から、AI が書いた報告文 (T) と、それを書いたときの文脈 (C) を取り出す。人手なし。

「変」を読み手の損で測るための材料 (scripts/reader_gold.py)。T は読み手と iwakan に渡す。C は採点側だけが使う。

- T: ユーザーの発言に対する、そのターンの最後の返答 (assistant の text)。--min-chars 未満は除く
- reader_history: 読み手 (ユーザー本人) がそれまでに見たやりとり全部 (ユーザーの発言と返答。作業の中身は含まない)
- C: そのターンのユーザーの発言、作業の記録 (道具の呼び出しと結果、途中の発言)、直前の数ターンのやりとり。
  長すぎるときは、道具の結果を切り詰め、古いものから落とす

    python scripts/build_report_contexts.py ~/.claude/projects/-workspace-iwakan/<id>.jsonl --out data/reports_ctx.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    out = []
    for c in content or []:
        if c.get("type") == "text":
            out.append(c["text"])
        elif c.get("type") == "tool_result":
            cc = c.get("content")
            out.append(text_of(cc) if isinstance(cc, list) else str(cc or ""))
    return "\n".join(out)


def clean_user(s: str) -> str:
    s = re.sub(r"<system-reminder>.*?</system-reminder>", "", s, flags=re.S)
    s = re.sub(r"<(command-[a-z-]+|local-command-[a-z]+)>.*?</\1>", "", s, flags=re.S)
    return s.strip()


def is_real_user(d: dict) -> bool:
    if d.get("type") != "user" or d.get("isMeta") or d.get("isCompactSummary"):
        return False
    c = d.get("message", {}).get("content")
    if isinstance(c, list) and any(x.get("type") == "tool_result" for x in c):
        return False
    t = clean_user(text_of(c))
    return bool(t) and not t.startswith("[Request interrupted") and "SYSTEM NOTIFICATION" not in t \
        and not t.startswith("<task-notification>") and not t.startswith("This session is being continued")


def clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n // 2] + f"\n…（{len(s) - n}字 省略）…\n" + s[-n // 2:]


def turns(path: Path) -> list[dict]:
    """ユーザーの発言ごとにまとめる: {user, events: [(kind, text)], final}"""
    out, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if is_real_user(d):
            cur = {"user": clean_user(text_of(d["message"]["content"])), "events": [], "ts": d.get("timestamp")}
            out.append(cur)
            continue
        if cur is None or d.get("type") not in ("assistant", "user"):
            continue
        for c in d.get("message", {}).get("content") or []:
            if not isinstance(c, dict):
                continue
            if c.get("type") == "text" and d["type"] == "assistant":
                cur["events"].append(("say", c["text"], d.get("timestamp")))
            elif c.get("type") == "tool_use":
                inp = c.get("input", {})
                desc = inp.get("description") or ""
                body = inp.get("command") or inp.get("prompt") or json.dumps(inp, ensure_ascii=False)
                cur["events"].append(("tool", f"[{c.get('name')}] {desc}\n{clip(str(body), 1500)}", None))
            elif c.get("type") == "tool_result":
                cc = c.get("content")
                cur["events"].append(("result", clip(text_of(cc) if isinstance(cc, list) else str(cc or ""), 2000), None))
    return out


def render_turn(t: dict, upto: int | None = None) -> str:
    parts = [f"【ユーザー】\n{t['user']}"]
    for kind, txt, _ in t["events"][:upto]:
        label = {"say": "【アシスタントの発言】", "tool": "【作業】", "result": "【作業の結果】"}[kind]
        parts.append(f"{label}\n{txt}")
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcripts", nargs="+")
    ap.add_argument("--min-chars", type=int, default=300)
    ap.add_argument("--max-ctx", type=int, default=40000)
    ap.add_argument("--history", type=int, default=3, help="C に入れる直前のターン数")
    ap.add_argument("--max-reader", type=int, default=80000, help="読み手が見てきたやりとりの上限 (字、新しい側を残す)")
    ap.add_argument("--writer", default="claude-opus-5-5")
    ap.add_argument("--out", default="data/reports_ctx.jsonl")
    args = ap.parse_args()
    rows = []
    for p in args.transcripts:
        ts = turns(Path(p))
        for i, t in enumerate(ts):
            says = [k for k, e in enumerate(t["events"]) if e[0] == "say"]
            if not says:
                continue
            last = says[-1]
            T = t["events"][last][1].strip()
            if len(T) < args.min_chars or not re.search(r"[ぁ-ん]", T):
                continue
            cur = render_turn(t, last)  # 返答そのものは C に入れない
            hist = []
            for h in ts[max(0, i - args.history):i]:
                hs = [e[1] for e in h["events"] if e[0] == "say"]
                hist.append(f"【ユーザー】\n{h['user']}\n\n【アシスタントの返答】\n{clip(hs[-1], 3000) if hs else ''}")
            budget = args.max_ctx - len(cur)
            hist_txt = ""
            for h in reversed(hist):
                if len(h) + len(hist_txt) > max(0, budget):
                    break
                hist_txt = h + "\n\n" + hist_txt
            C = ("# これまでのやりとり (抜粋)\n\n" + hist_txt if hist_txt else "") + "# このターン\n\n" + clip(cur, args.max_ctx)
            # 読み手 (ユーザー本人) が見てきたもの: それまでの全ターンのユーザーの発言と返答 (作業の中身は含まない)
            seen = []
            for h in ts[:i]:
                hs = [e[1] for e in h["events"] if e[0] == "say"]
                seen.append(f"【ユーザー】\n{h['user']}\n\n【アシスタントの返答】\n{hs[-1] if hs else ''}")
            reader_history = "\n\n".join(seen)[-args.max_reader:]
            rid = "rep-" + hashlib.sha1(T.encode()).hexdigest()[:10]
            rows.append({"id": rid, "use": "tech", "scene": "エンジニアへの作業報告 (チャット)", "text": T, "context": C,
                         "user": t["user"], "reader_history": reader_history, "writer": args.writer, "timestamp": t["events"][last][2]})
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} 件 -> {args.out} (T 計 {sum(len(r['text']) for r in rows)}字, C 平均 {sum(len(r['context']) for r in rows) // max(1, len(rows))}字)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
