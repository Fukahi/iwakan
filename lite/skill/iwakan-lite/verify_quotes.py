"""指摘の引用が本文にそのまま含まれているかを確かめる (iwakan 簡易版)。

使い方: python3 verify_quotes.py <本文のファイル> <指摘の JSON ファイル>
指摘の JSON は {"findings": [{"quote": "…", ...}]} か、その配列。
見つかった指摘には start と end (文字位置) を付け、見つからない指摘は not_found に入れて出力する。
空白の違いと全角・半角 (NFKC) の違いだけは許す。それ以外は一字一句の一致が要る。
"""
import json
import sys
import unicodedata


def _norm(s):
    out, idx = [], []
    for i, ch in enumerate(s):
        if ch.isspace():
            continue
        for c in unicodedata.normalize("NFKC", ch):
            if not c.isspace():
                out.append(c)
                idx.append(i)
    return "".join(out), idx


def locate(text, quote, used):
    hits = []
    i = text.find(quote) if quote else -1
    while i != -1:
        hits.append((i, i + len(quote)))
        i = text.find(quote, i + 1)
    if not hits and quote:
        nt, tmap = _norm(text)
        nq, _ = _norm(quote)
        if nq:
            i = nt.find(nq)
            while i != -1:
                hits.append((tmap[i], tmap[i + len(nq) - 1] + 1))
                i = nt.find(nq, i + 1)
    for h in hits:
        if h not in used:
            return h, len(hits)
    return (hits[0], len(hits)) if hits else (None, 0)


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        text = f.read()
    with open(argv[2], encoding="utf-8") as f:
        data = json.load(f)
    findings = data.get("findings", []) if isinstance(data, dict) else data
    found, not_found, used = [], [], set()
    for it in findings:
        quote = it.get("quote") if isinstance(it, dict) else None
        pos, n = locate(text, quote, used) if isinstance(quote, str) else (None, 0)
        if pos is None:
            not_found.append(it)
            continue
        used.add(pos)
        item = {**it, "start": pos[0], "end": pos[1], "quote_in_text": text[pos[0]:pos[1]]}
        if n > 1:
            item["occurrences"] = n
        found.append(item)
    print(json.dumps({"found": found, "not_found": not_found}, ensure_ascii=False, indent=2))
    return 1 if not_found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
