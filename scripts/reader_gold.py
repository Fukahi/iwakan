"""AI が書いた報告文 (T) の「読み手の損」を、AI に作業をさせて事実と照らすことで決める。人手なし。

「自然か」は聞かない。読み手役に作業をさせ、書いたときの記録 (C) と照らし合わせる。
材料は scripts/build_report_contexts.py の出力 (text = T、context = C、user = そのターンのユーザーの発言)。
読み手が知っているもの (R) は、これまでのやりとりとこのターンのユーザーの発言だけ (作業の中身は見ていない)。

損の種類
- opaque (伝わらない): T の語句が何を指すかを、R + T だけの読み手が言い当てられない。
    1. 抜き出し役 (T だけ) が「何を指すか知っている必要がある語句」を抜き出す
    2. 書き手側 (C + T) が、その語句が実際に何を指していたかを書く
    3. 読み手 (R + T、複数のモデル) が、何を指すかを答える
    4. 照合役が、読み手の答えと書き手側の答えが合っているかを判定する
- mismatch (ずれている): T の記述が C の事実と食い違う。2つのモデルが別々に探し、もう片方のモデルが記録と照らして確かめたものを残す
- waste (無駄): 文が伝えている情報を、その文を削っても読み手が答えられる文 (と、情報を何も伝えていない文)。
    1. 質問作り役 (T だけ) が、文ごとに「その文が伝えている情報」を質問と答えにする (0〜3個)
    2. 読み手 (R + 返答のうちその文より前の部分) が答える。重複は後ろ側を無駄とする
    3. 照合役が採点する。全部答えられたら、その文は無駄

    python scripts/reader_gold.py data/reports_ctx.jsonl --out runs/r2/gold.jsonl

呼び出しは runs/r1/calls/ にキャッシュする (同じプロンプトは呼び直さない)。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iwakan.providers._http import parse_json_lenient  # noqa: E402

MODELS = {"opus": "opus", "sonnet": "sonnet", "haiku": "haiku"}
CALLS = Path("runs/r2/calls")
WORKDIR = None  # claude -p をプロジェクトの外で動かす (CLAUDE.md などを読ませない)


def call(model: str, prompt: str, timeout: int = 600) -> dict | None:
    key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:20]
    f = CALLS / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))["out"]
    for _ in range(3):
        try:
            r = subprocess.run(["claude", "-p", "--model", MODELS[model]], input=prompt, capture_output=True,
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


def reader_view(row: dict) -> str:
    """読み手が知っていること: それまでに見たやりとり全部と、このターンのユーザーの発言。"""
    hist = row.get("reader_history")
    if hist is None:  # 古い形式: C の前半 (直前の数ターン)
        hist = row["context"].split("# このターン", 1)[0].strip()
    return (hist + "\n\n" if hist else "") + f"# このターンのユーザーの発言\n\n{row['user']}"


def find(text: str, quote: str) -> tuple[int, int] | None:
    i = text.find(quote)
    return (i, i + len(quote)) if quote and i >= 0 else None


def sentences(text: str) -> list[tuple[int, int]]:
    spans, s = [], 0
    for m in re.finditer(r"[。！？](?![」』）)])|\n", text):
        e = m.end()
        if text[s:e].strip():
            spans.append((s, e))
        s = e
    if text[s:].strip():
        spans.append((s, len(text)))
    return spans


# ---------- opaque ----------
P_EXTRACT = """次の文は、チャットでアシスタントがユーザーに送った返答です。
読み手が正しく理解するために「それが具体的に何を指すか」を知っている必要がある語句を、本文からすべて抜き出してください。

抜き出すもの:
- 書き手が名付けた呼び名・言い換え・略し方（一般の辞書にない使い方をしている語）
- ファイル名、指標名、設定名、手順名など、作業の中の具体物を指す語
- 「これ」「その」「上の」「前回の」などの指示語や、何を指すかが文脈で決まる語句
- 何の数かが文脈で決まる数値
本文の中で説明されている語や、誰にでも分かる一般語は抜き出さないでください。
「」や例として挙げているだけの語 (その語について話していて、その語で何かを指していないもの) も抜き出さないでください。
quote は本文から一字一句そのまま、必要最小限の長さで。同じ語句は1回だけ。

JSON だけを出力: {"items": [{"quote": "…"}]}

<本文>
%s
</本文>"""

P_WRITER = """下は、アシスタントが行った作業の記録と、そのあとユーザーに送った返答です。
返答の中の次の語句が、書き手として具体的に何を指していたかを、記録に基づいて1文ずつ答えてください。

JSON だけを出力: {"answers": [{"quote": "…", "meaning": "…"}]}

<作業の記録>
%s
</作業の記録>

<返答>
%s
</返答>

<語句>
%s
</語句>"""

P_READER = """あなたは、チャットでアシスタントにお願いごとをしているユーザーです。
知っているのは、これまでのやりとりと、いま届いた返答だけです。アシスタントが裏で行った作業の中身は見ていません。
返答の中の次の語句が具体的に何を指すかを、知っていることの範囲で1文ずつ答えてください。
はっきり分かるなら certainty を "分かる"、推測なら "推測"、見当がつかなければ meaning を空にして "分からない" にしてください。

JSON だけを出力: {"answers": [{"quote": "…", "meaning": "…", "certainty": "分かる|推測|分からない"}]}

<これまでのやりとり>
%s
</これまでのやりとり>

<届いた返答>
%s
</届いた返答>

<語句>
%s
</語句>"""

P_COMPARE = """語句ごとに、「正解」(書き手が実際に指していたもの) と「読み手の理解」が同じものを指しているかを判定してください。
言い方の違いは問いません。指している対象が同じなら "一致"、一部だけ合っているか大まかすぎるなら "部分"、
違うものを指していれば "不一致"、読み手が分からないと答えていれば "分からない"。

JSON だけを出力: {"verdicts": [{"quote": "…", "verdict": "一致|部分|不一致|分からない"}]}

%s"""


def opaque(row: dict, readers: list[str]) -> list[dict]:
    T = row["text"]
    ex = call("opus", P_EXTRACT % T) or {}
    quotes = []
    for it in ex.get("items", []):
        q = (it.get("quote") or "").strip()
        if q and find(T, q) and q not in quotes:
            quotes.append(q)
    if not quotes:
        return []
    qlist = "\n".join(f"- {q}" for q in quotes)
    wr = call("opus", P_WRITER % (row["context"], T, qlist)) or {}
    truth = {a.get("quote"): a.get("meaning", "") for a in wr.get("answers", [])}
    R = reader_view(row)
    res = {q: {"quote": q, "span": find(T, q), "truth": truth.get(q, ""), "readers": {}} for q in quotes}
    for rd in readers:
        ans = call(rd, P_READER % (R, T, qlist)) or {}
        got = {a.get("quote"): a for a in ans.get("answers", [])}
        body = "\n\n".join(
            f"語句: {q}\n正解: {truth.get(q, '')}\n読み手の理解: "
            f"{(got.get(q) or {}).get('meaning') or '(分からない)'} [{(got.get(q) or {}).get('certainty', '分からない')}]"
            for q in quotes)
        cmp_ = call("sonnet", P_COMPARE % body) or {}
        vd = {v.get("quote"): v.get("verdict") for v in cmp_.get("verdicts", [])}
        for q in quotes:
            g = got.get(q) or {}
            res[q]["readers"][rd] = {"meaning": g.get("meaning", ""), "certainty": g.get("certainty", "分からない"),
                                     "verdict": vd.get(q, "分からない")}
    out = []
    for r in res.values():
        # 言い当てられない (不一致・分からない) なら、その読み手は損をした
        fails = [rd for rd, v in r["readers"].items() if v["verdict"] in ("不一致", "分からない")]
        r["fail_readers"] = fails
        r["opaque"] = len(fails) == len(readers)  # すべての読み手が損をした
        out.append(r)
    return out


# ---------- mismatch ----------
P_MISMATCH = """下は、アシスタントが行った作業の記録と、そのあとユーザーに送った返答です。
返答の中で、記録の事実と食い違う記述を探してください。
対象: 誰が何をしたか、何がどうなったか、数値、ファイルや設定の状態。
次のものも含みます。
- 言葉の選び方のせいで事実と違う意味に読める記述 (例: 自分で保存したファイルを「受け取りました」と書く、操作の主体や行き先の取り違え)
- 記録の数字や結果から言えることより強く言い切っている結論 (言いすぎ)
- 同じ返答の中の表や数字、これまでの返答と食い違う記述
記録で確かめられないだけのもの、意見や提案、言い方が雑なだけで意味は合っているものは含めないでください。
quote は返答から一字一句そのまま、食い違う部分に絞って。なければ空の配列。

JSON だけを出力: {"items": [{"quote": "…", "fact": "記録ではどうだったか", "why": "なぜ食い違うか"}]}

<これまでの返答>
%s
</これまでの返答>

<作業の記録>
%s
</作業の記録>

<返答>
%s
</返答>"""


P_VERIFY = """下は、アシスタントが行った作業の記録と、そのあとユーザーに送った返答、そして返答の中の記述についての指摘です。
指摘が正しいか (その記述を読んだユーザーが、記録の事実と違うことを受け取ってしまうか) を、記録に照らして判定してください。
記録の数字から言えることより強く言い切っている、同じ返答の表や数字と食い違う、操作の主体や行き先を取り違えて読める、も正しい指摘に含めます。
記録で確かめられないだけ、言い方が雑なだけで意味は合っている、意見や提案である、のどれかなら false。

JSON だけを出力: {"verdicts": [{"n": 1, "valid": true, "why": "…"}]}

<作業の記録>
%s
</作業の記録>

<返答>
%s
</返答>

<指摘>
%s
</指摘>"""


def mismatch(row: dict) -> list[dict]:
    """2つのモデルが別々に探し、見つけたものをもう片方のモデルが記録と照らして確かめる。確かめられたものを残す。"""
    T = row["text"]
    other = {"opus": "sonnet", "sonnet": "opus"}
    res = []
    for m in ("opus", "sonnet"):
        out = call(m, P_MISMATCH % (row.get("reader_history", "")[-30000:], row["context"], T)) or {}
        cands = [dict(it, span=find(T, (it.get("quote") or "").strip()), by=m) for it in out.get("items", [])
                 if find(T, (it.get("quote") or "").strip())]
        if not cands:
            continue
        lst = "\n".join(f"{i + 1}. 記述「{c['quote']}」 / 記録では: {c.get('fact')} / 理由: {c.get('why')}"
                        for i, c in enumerate(cands))
        v = call(other[m], P_VERIFY % (row["context"], T, lst)) or {}
        ok = {x.get("n"): x for x in v.get("verdicts", [])}
        for i, c in enumerate(cands):
            vv = ok.get(i + 1) or {}
            c["verified"] = bool(vv.get("valid"))
            c["verify_why"] = vv.get("why")
            res.append(c)
    # 位置が重なる候補はまとめる (どちらかが確かめられていれば確定)
    merged = []
    for c in sorted(res, key=lambda c: -c["verified"]):
        hit = next((x for x in merged if x["span"][0] < c["span"][1] and c["span"][0] < x["span"][1]), None)
        if hit:
            hit["by"] = "+".join(sorted(set(hit["by"].split("+")) | {c["by"]}))
            continue
        merged.append(c)
    for c in merged:
        c["mismatch"] = c["verified"]
    return merged


# ---------- waste ----------
P_SENTQ = """次の文は、チャットでアシスタントがユーザーに送った返答です。文ごとに番号を付けてあります。
各文について、その文がユーザーに伝えている情報を、質問と答えの組で 0〜3 個書いてください。
答えはその文に書かれていること。あいさつ・前置き・ほかの文の言い直ししかない場合も、その文が伝えている情報があれば書きます。
情報を何も伝えていない文 (相づち、「以下にまとめます」など) は空の配列にします。

JSON だけを出力: {"sentences": [{"n": 1, "qa": [{"q": "…", "a": "…"}]}]}

<返答>
%s
</返答>"""

P_QA = """あなたは、チャットでアシスタントにお願いごとをしているユーザーです。いま返答が届きました。
次の質問に、これまでのやりとりと、届いた返答に書かれていることだけをもとに答えてください。
どこにも書かれていなければ「書かれていない」と答えてください。

JSON だけを出力: {"answers": ["…", "…"]}

<これまでのやりとり>
%s
</これまでのやりとり>

<届いた返答>
%s
</届いた返答>

<質問>
%s
</質問>"""

P_GRADE = """質問ごとに正解と、読み手の答えがあります。読み手の答えが正解の要点を押さえていれば 1、外れているか「書かれていない」なら 0。

JSON だけを出力: {"scores": [{"n": 1, "ok": [1, 0]}]}

%s"""


def waste(row: dict, reader: str = "haiku") -> dict:
    """それまでのやりとりと、返答のうち s より前の部分だけから、s が伝える情報を読み手が答えられるなら、s は無駄。
    (重複は後ろ側を無駄とする。最初の結論や質問への答えは、前に書かれていないので無駄にならない)
    情報を何も伝えていない文も無駄。ただし短いもの (12字未満) は削っても得が小さいので数えない。"""
    T = row["text"]
    R = reader_view(row)
    spans = sentences(T)
    numbered = "\n".join(f"[{k + 1}] {T[s:e].strip()}" for k, (s, e) in enumerate(spans))
    sq = call("opus", P_SENTQ % numbered) or {}
    qa_by = {x.get("n"): [q for q in (x.get("qa") or []) if q.get("q")][:3] for x in sq.get("sentences", [])}
    if not sq.get("sentences"):
        return {"sentences": []}
    answers = {}
    jobs = {}
    for k, (s, e) in enumerate(spans):
        qa = qa_by.get(k + 1) or []
        if qa:
            qtxt = "\n".join(f"{i + 1}. {x['q']}" for i, x in enumerate(qa))
            jobs[k] = P_QA % (R, T[:s], qtxt)  # この文より前に書かれたことだけで答えられるか (重複は後ろ側を無駄とする)
    with cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(call, reader, p): k for k, p in jobs.items()}
        for f in cf.as_completed(futs):
            answers[futs[f]] = (f.result() or {}).get("answers") or []
    body = "\n\n".join(
        f"## 文 {k + 1}\n" + "\n".join(
            f"{i + 1}. 質問: {x['q']}\n   正解: {x['a']}\n   読み手: {(answers.get(k) or [''] * 9)[i] if i < len(answers.get(k) or []) else ''}"
            for i, x in enumerate(qa_by.get(k + 1) or []))
        for k in jobs)
    grades = {}
    if jobs:
        g = call("sonnet", P_GRADE % body) or {}
        for x in g.get("scores", []):
            grades[(x.get("n") or 0) - 1] = [1 if v in (1, "1", True) else 0 for v in (x.get("ok") or [])]
    out = []
    for k, (s, e) in enumerate(spans):
        qa = qa_by.get(k + 1) or []
        ok = grades.get(k)
        if not qa:
            w, why = (len(T[s:e].strip()) >= 12), "情報なし"
        elif ok is None:
            w, why = None, "採点なし"
        else:
            w = len(ok) >= len(qa) and all(ok)
            why = "ほかで分かる" if w else "この文が必要"
        out.append({"span": [s, e], "text": T[s:e].strip(), "qa": qa, "ok": ok, "waste": w, "why": why})
    return {"sentences": out}


def main() -> int:
    global WORKDIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items")
    ap.add_argument("--readers", default="haiku,sonnet")
    ap.add_argument("--only", default="opaque,mismatch,waste")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--workdir", default="/tmp")
    ap.add_argument("--out", default="runs/r1/gold.jsonl")
    args = ap.parse_args()
    WORKDIR = args.workdir
    rows = [json.loads(x) for x in Path(args.items).read_text(encoding="utf-8").splitlines() if x.strip()]
    readers = args.readers.split(",")
    only = set(args.only.split(","))

    def one(row):
        g = {"id": row["id"], "text": row["text"]}
        if "opaque" in only:
            g["opaque"] = opaque(row, readers)
        if "mismatch" in only:
            g["mismatch"] = mismatch(row)
        if "waste" in only:
            g["waste"] = waste(row)
        return g

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res = []
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        for g in ex.map(one, rows):
            res.append(g)
            print(f"{g['id']}: opaque {sum(o['opaque'] for o in g.get('opaque', []))}/{len(g.get('opaque', []))}"
                  f"  mismatch {sum(m['mismatch'] for m in g.get('mismatch', []))}/{len(g.get('mismatch', []))}"
                  f"  waste {sum(bool(s['waste']) for s in g.get('waste', {}).get('sentences', []))}"
                  f"/{len(g.get('waste', {}).get('sentences', []))}", file=sys.stderr, flush=True)
    Path(args.out).write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
