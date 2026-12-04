"""人間が書いた文に不自然さを1か所だけ規則で入れ、位置と分類が分かった陽性を作る (人手・LLM なし)。

入力は scripts/build_corpus.py の items.jsonl。出力は2つ。

- 注入済みの items (id は "<元の id>+<分類>")
- 正解 annotations.jsonl。export_annotations.py と同じ形で、annotator は "inject:rule"。
  元の人間文も "none": true の行として書き、陰性の正解にする。

規則で作れる分類だけを扱う (S1, L4, R2, D1, D2, D3, D4)。会話・引用 (「」『』) の中には入れない。
S2 は連続する地の文3つに同じ代名詞を入れ、正解は3か所 (どれか1つを拾えば当たり)。
S2・L1・L2・L3・S3・R1・C1 は規則ではうまく作れないので、ここでは測らない。

    python scripts/inject.py data/human.jsonl --items-out data/injected.jsonl --ann-out data/annotations.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SENT_END = re.compile(r"[。！？!?]")

# L4: 日本語で言える語にカタカナ語・英語を添える
L4_GLOSS = {
    "重要": "重要（important）", "問題": "問題（issue）", "目的": "目的（purpose）", "影響": "影響（インパクト）",
    "方法": "方法（メソッド）", "結果": "結果（result）", "関係": "関係（relationship）", "協力": "コラボレーション",
    "計画": "計画（plan）", "理由": "理由（reason）", "経験": "経験（experience）", "解決": "ソリューション",
    "確認": "チェック", "変更": "変更（change）", "役割": "ロール", "能力": "スキル", "機会": "チャンス（opportunity）",
    "評価": "評価（evaluation）", "特徴": "特徴（feature）", "成功": "成功（success）",
}
# D1: 質問の復唱・前置き
D1_OPENERS = {
    "tech": "ご質問ありがとうございます。それでは、ご質問の内容について詳しく説明していきます。",
    "fiction": "それでは、ご依頼いただいた物語の続きをお書きします。",
    "chat": "ご質問ありがとうございます。お答えしますね。",
}
# D3: 定型的な締め
D3_CLOSINGS = {
    "tech": "いかがでしたか？この記事が少しでも参考になれば幸いです。",
    "fiction": "いかがでしたでしょうか。この物語が皆さんの心に残れば幸いです。",
    "chat": "いかがでしたか？何か他に気になることがあれば、お気軽にどうぞ！",
}
# D2: 言わなくても伝わる感情・意図の説明
D2_EXPLAIN = {
    "fiction": "これは、登場人物の複雑な心境を象徴していると言えるでしょう。",
    "tech": "つまり、このことは非常に重要な意味を持っているということです。",
    "chat": "これは、私があなたのことを大切に思っているからこそ言っているのです。",
}


def quote_mask(text: str) -> list[bool]:
    """「」『』の中 (会話・引用) の位置を True にする。会話の中は話し言葉なので注入しない。"""
    mask, depth = [False] * len(text), 0
    for i, ch in enumerate(text):
        if ch in "「『":
            depth += 1
        mask[i] = depth > 0
        if ch in "」』" and depth:
            depth -= 1
    return mask


def sentences(text: str) -> list[tuple[int, int]]:
    """文の (start, end) を返す。end は句点の直後。改行も文の区切りにする。"""
    out, start = [], 0
    for i, ch in enumerate(text):
        if SENT_END.match(ch) or ch == "\n":
            j = i + 1
            while j < len(text) and text[j] in "」』）)":
                j += 1
            if text[start:j].strip():
                out.append((start, j))
            start = j
    if text[start:].strip():
        out.append((start, len(text)))
    return out


def narration(text: str) -> list[tuple[int, int]]:
    """地の文の文。会話・引用の中を含む文、記号で始まる文、短すぎる文は除く。"""
    mask = quote_mask(text)
    res = []
    for s, e in sentences(text):
        while s < e and text[s] in " \u3000\n":
            s += 1
        if e - s < 12 or text[s] in "「『（(―—…・" or any(mask[s:e]):
            continue
        res.append((s, e))
    return res


def outside_quotes(text: str, matches):
    mask = quote_mask(text)
    return [m for m in matches if not any(mask[m.start():m.end()])]


def finding(text: str, start: int, end: int, cat: str, sev: int) -> dict:
    return {"start": start, "end": end, "quote": text[start:end], "category": cat, "severity": sev}


def inj_insert(text: str, pos: int, ins: str, cat: str, sev: int) -> tuple[str, list[dict]]:
    new = text[:pos] + ins + text[pos:]
    return new, [finding(new, pos, pos + len(ins), cat, sev)]


def inj_replace(text: str, s: int, e: int, rep: str, cat: str, sev: int) -> tuple[str, list[dict]]:
    new = text[:s] + rep + text[e:]
    return new, [finding(new, s, s + len(rep), cat, sev)]


def do_S2(text, use, rng):
    """連続する地の文3つの頭に同じ代名詞を入れる (「入れすぎ」は繰り返しで初めて不自然になる)。"""
    ns = narration(text)
    runs = []
    for i in range(len(ns) - 2):
        trio = ns[i:i + 3]
        if all(trio[k + 1][0] - trio[k][1] <= 2 for k in range(2)) and \
                not any(re.match(r"(私|僕|俺|彼|彼女|それ|これ)は", text[s:e]) for s, e in trio):
            runs.append(trio)
    if not runs:
        return None
    trio = rng.choice(runs)
    pron = rng.choice(["彼は、", "私は、"]) if use == "fiction" else "それは、"
    new, fs, shift = text, [], 0
    for s, _ in trio:
        pos = s + shift
        new = new[:pos] + pron + new[pos:]
        shift += len(pron)
        fs.append(finding(new, pos, pos + len(pron), "S2", 1))
    # 先に作った finding の位置は、後の挿入より前なので動かない
    return new, [finding(new, f["start"], f["end"], "S2", 1) for f in fs]


def do_S1(text, use, rng):
    """「〜できる」を「〜することができる」にする。"""
    cands = outside_quotes(text, re.finditer(r"([\u4e00-\u9fff]{2})(できる|できた|できない)", text))
    if not cands:
        return None
    m = rng.choice(cands)
    rep = {"できる": "することができる", "できた": "することができた", "できない": "することができない"}[m.group(2)]
    return inj_replace(text, m.start(2), m.end(2), rep, "S1", 1)


def do_L4(text, use, rng):
    cands = [(m, w) for w in L4_GLOSS for m in outside_quotes(text, re.finditer(w, text))]
    if not cands:
        return None
    m, w = rng.choice(cands)
    return inj_replace(text, m.start(), m.end(), L4_GLOSS[w], "L4", 1)


def do_R2(text, use, rng):
    """地の文の文体がはっきりしているときだけ、地の文の文末1つを逆の文体にする。"""
    ends = [text[s:e] for s, e in narration(text)]
    desu = sum(bool(re.search(r"(です|ます|でした|ました)。$", x)) for x in ends)
    plain = sum(bool(re.search(r"(だ|である|た|る|い|ぬ|う)。$", x)) for x in ends) - desu
    mask = quote_mask(text)
    if plain >= 3 and desu == 0:
        pat, table = r"(である|だった|のだ)。", {"である": "です", "だった": "でした", "のだ": "のです"}
    elif desu >= 3 and plain <= 1:
        pat, table = r"(です|でした)。", {"です": "である", "でした": "であった"}
    else:
        return None
    cands = [m for m in re.finditer(pat, text) if not mask[m.start()]]
    if not cands:
        return None
    m = rng.choice(cands)
    return inj_replace(text, m.start(1), m.end(1), table[m.group(1)], "R2", 2)


def do_D1(text, use, rng):
    return inj_insert(text, 0, D1_OPENERS.get(use, D1_OPENERS["chat"]), "D1", 2)


def do_D3(text, use, rng):
    end = len(text.rstrip())
    sep = "" if text[:end].endswith("\n") else "\n"
    closing = D3_CLOSINGS.get(use, D3_CLOSINGS["chat"])
    new = text[:end] + sep + closing + text[end:]
    s = end + len(sep)
    return new, [finding(new, s, s + len(closing), "D3", 2)]


def do_D2(text, use, rng):
    cands = narration(text)
    if len(cands) < 2:
        return None
    _, e = rng.choice(cands[:-1])
    ins = D2_EXPLAIN.get(use, D2_EXPLAIN["chat"])
    if not re.search(r"(です|ます|でした|ました)。", text):  # だ・である体の文章には同じ文体で入れる (R2 と混ざらないように)
        ins = ins.replace("と言えるでしょう。", "と言えるだろう。").replace("ということです。", "ということである。").replace("言っているのです。", "言っているのだ。")
    return inj_insert(text, e, ins, "D2", 2)


def do_D4(text, use, rng):
    cands = outside_quotes(text, re.finditer(r"[\u4e00-\u9fff\u30a0-\u30ff]{3,8}", text))
    if not cands:
        return None
    m = rng.choice(cands)
    return inj_replace(text, m.start(), m.end(), f"**{m.group(0)}**", "D4", 1)


# S2 は規則だと主語が二重になり文が壊れるため使わない (do_S2 は残す)。
INJECTORS = {"S1": do_S1, "L4": do_L4, "R2": do_R2, "D1": do_D1, "D2": do_D2, "D3": do_D3, "D4": do_D4}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items")
    ap.add_argument("--items-out", default="data/injected.jsonl")
    ap.add_argument("--ann-out", default="data/annotations.jsonl")
    ap.add_argument("--per-item", type=int, default=2, help="1つの人間文から作る注入版の数 (分類は変える)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    items = [json.loads(line) for line in Path(args.items).read_text(encoding="utf-8").splitlines() if line.strip()]
    out_items, anns = [], []
    counts: dict[str, int] = {}
    for it in items:
        base = {k: it.get(k) for k in ("id", "use", "scene", "text", "source", "generator", "generator_family", "split", "license")}
        anns.append({**base, "annotator": "inject:rule", "done": True, "none": True, "findings": [], "kind": "negative"})
        # 少ない分類から優先して選び、分類の件数を均す
        cats = sorted(INJECTORS, key=lambda c: (counts.get(c, 0), rng.random()))
        made = 0
        for cat in cats:
            if made >= args.per_item:
                break
            r = INJECTORS[cat](it["text"], it["use"], rng)
            if r is None:
                continue
            new_text, fs = r
            assert all(new_text[f["start"]:f["end"]] == f["quote"] for f in fs)
            new = {**base, "id": f"{it['id']}+{cat}", "text": new_text, "generator": "inject:rule",
                   "generator_family": "rule", "parent": it["id"]}
            out_items.append(new)
            anns.append({**{k: new.get(k) for k in base}, "annotator": "inject:rule", "done": True, "none": False,
                         "findings": fs, "kind": "injected", "parent": it["id"]})
            counts[cat] = counts.get(cat, 0) + 1
            made += 1
    Path(args.items_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.items_out, "w", encoding="utf-8") as fo:
        for d in out_items:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(args.ann_out, "w", encoding="utf-8") as fo:
        for d in anns:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{len(out_items)} injected ({counts}), {len(items)} negatives")


if __name__ == "__main__":
    main()
