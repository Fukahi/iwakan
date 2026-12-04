"""人間が書いた日本語を取り込み、評価用の items.jsonl を作る (人手なし)。

- tech: 日本語 Wikipedia のランダム記事の本文段落 (CC BY-SA 4.0)。既定は HF の 2023-11 ダンプ、--wiki-source api で 2022-01-01 より前の版。
- fiction: 青空文庫の新字新仮名・著作権なし・日本の小説 (NDC 913) の一節 (パブリックドメイン)。

どちらも生成 AI が広まる前の文なので「自然な文 (陰性)」として扱う。
split は id のハッシュで dev / pool に分け、pool からは周回ごとに未使用の test を取り出す
(scripts/eval.py の --split test を参照)。

    python scripts/build_corpus.py --wiki 150 --aozora 150 --out data/human.jsonl
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path

UA = "iwakan-eval/0.1 (corpus builder)"
WIKI_API = "https://ja.wikipedia.org/w/api.php"
AOZORA_INDEX = "https://www.aozora.gr.jp/index_pages/list_person_all_extended_utf8.zip"
CUTOFF = "2022-01-01T00:00:00Z"
MIN_CHARS, MAX_CHARS = 200, 800


def get(url: str, retries: int = 8) -> bytes:
    if "wikipedia" in url:
        time.sleep(2.5)  # 429 を避ける
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            print(f"retry {url[:80]}: {e}", file=sys.stderr)
            time.sleep(min(120, 5 * 2 ** i))
    raise RuntimeError


def split_of(item_id: str, dev_ratio: float) -> str:
    h = int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < dev_ratio else "pool"


class _Text(HTMLParser):
    """<p> 単位で本文を集める。ルビの読み (rt/rp)、注、表、脚注番号は捨てる。"""

    SKIP = {"rt", "rp", "sup", "table", "style", "script", "math"}

    def __init__(self, block_tags=("p",), collect_all=False):
        super().__init__()
        self.collect_all = collect_all
        self.block_tags = set(block_tags)
        self.skip = 0
        self.buf: list[str] = []
        self.blocks: list[str] = []
        self.in_block = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        if tag in self.block_tags:
            self.in_block += 1
        if tag == "br" and self.in_block == 0:
            self.buf.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag in self.block_tags and self.in_block:
            self.in_block -= 1
            self.flush()

    def handle_data(self, data):
        if not self.skip and (self.in_block or self.collect_all):
            self.buf.append(data)

    def flush(self):
        t = "".join(self.buf).strip()
        if t:
            self.blocks.append(t)
        self.buf = []


def clean(t: str) -> str:
    t = re.sub(r"\[\d+\]|\[注 ?\d+\]|\[要出典[^\]]*\]", "", t)
    t = re.sub(r"[ \t　]+\n", "\n", t)
    return t.strip()


def ok_japanese(t: str) -> bool:
    if not (MIN_CHARS <= len(t) <= MAX_CHARS):
        return False
    kana = len(re.findall(r"[぀-ヿ]", t))
    latin = len(re.findall(r"[A-Za-z]", t))
    return kana / len(t) > 0.2 and latin / len(t) < 0.05


def merge_blocks(blocks: list[str]) -> list[str]:
    """短い段落をつないで MIN..MAX 字の塊にする。"""
    out, cur = [], ""
    for b in blocks:
        b = clean(b)
        if not b:
            continue
        cand = (cur + "\n" + b) if cur else b
        if len(cand) > MAX_CHARS:
            if MIN_CHARS <= len(cur):
                out.append(cur)
            cur = b if len(b) <= MAX_CHARS else ""
        else:
            cur = cand
    if MIN_CHARS <= len(cur) <= MAX_CHARS:
        out.append(cur)
    return out


def wiki_items(n: int, rng: random.Random, dev_ratio: float, on_item=None) -> list[dict]:
    items: list[dict] = []
    seen: set[int] = set()
    while len(items) < n:
        q = urllib.parse.urlencode({"action": "query", "list": "random", "rnnamespace": 0, "rnlimit": 20, "format": "json"})
        for page in json.loads(get(f"{WIKI_API}?{q}"))["query"]["random"]:
            if len(items) >= n or page["id"] in seen:
                continue
            seen.add(page["id"])
            q = urllib.parse.urlencode({
                "action": "query", "prop": "revisions", "pageids": page["id"], "rvlimit": 1,
                "rvstart": CUTOFF, "rvdir": "older", "rvprop": "ids|timestamp", "format": "json",
            })
            revs = json.loads(get(f"{WIKI_API}?{q}"))["query"]["pages"][str(page["id"])].get("revisions")
            if not revs:
                continue  # 2022 年以降に作られた記事
            oldid = revs[0]["revid"]
            q = urllib.parse.urlencode({"action": "parse", "oldid": oldid, "prop": "text", "format": "json", "disablelimitreport": 1})
            try:
                html = json.loads(get(f"{WIKI_API}?{q}"))["parse"]["text"]["*"]
            except Exception:  # noqa: BLE001
                continue
            p = _Text()
            p.feed(html)
            chunks = [c for c in merge_blocks(p.blocks) if ok_japanese(c)]
            if not chunks:
                continue
            text = rng.choice(chunks)
            iid = f"wiki-{oldid}"
            items.append({
                "id": iid, "use": "tech", "scene": None, "text": text,
                "source": f"https://ja.wikipedia.org/w/index.php?oldid={oldid}", "title": page["title"],
                "generator": "human", "generator_family": "human", "license": "CC BY-SA 4.0",
                "split": split_of(iid, dev_ratio),
            })
            if on_item:
                on_item(items[-1])
            print(f"wiki {len(items)}/{n} {page['title']}", file=sys.stderr)
    return items


HF_ROWS = "https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia&config=20231101.ja&split=train"


def wiki_hf_items(n: int, rng: random.Random, dev_ratio: float, skip: set | None = None) -> list[dict]:
    """Hugging Face の wikimedia/wikipedia (20231101.ja) からランダムに取る。API 版より速いが、
    2023-11 時点の版なので 2022 年以降の編集を含みうる (記録に残すこと)。"""
    total = json.loads(get(f"{HF_ROWS}&offset=0&length=1"))["num_rows_total"]
    items: list[dict] = []
    while len(items) < n:
        off = rng.randrange(total - 10)
        for r in json.loads(get(f"{HF_ROWS}&offset={off}&length=10"))["rows"]:
            row = r["row"]
            iid = f"wiki-{row['id']}"
            if len(items) >= n or iid in (skip or ()):
                continue
            paras = [p for p in row["text"].split("\n\n") if "\n" not in p.strip()]  # 見出しや一覧を除く
            chunks = [c for c in merge_blocks(paras) if ok_japanese(c)]
            if not chunks:
                continue
            items.append({
                "id": iid, "use": "tech", "scene": None, "text": rng.choice(chunks),
                "source": row["url"], "title": row["title"],
                "generator": "human", "generator_family": "human", "license": "CC BY-SA 4.0 (Wikipedia 2023-11-01 dump)",
                "split": split_of(iid, dev_ratio),
            })
            print(f"wiki-hf {len(items)}/{n} {row['title']}", file=sys.stderr)
            break  # 近い行は似た記事なので、1回に1件だけ取る
    return items


def aozora_items(n: int, rng: random.Random, dev_ratio: float, skip: set | None = None) -> list[dict]:
    z = zipfile.ZipFile(io.BytesIO(get(AOZORA_INDEX)))
    rows = list(csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8-sig")))[1:]
    cands, seen = [], set()
    for r in rows:
        if r[9] != "新字新仮名" or r[10] != "なし" or r[23] != "著者" or not r[8].startswith("NDC 913"):
            continue
        born = r[24][:4]
        if not born.isdigit() or int(born) < 1880 or not r[50] or r[0] in seen or f"aozora-{r[0]}" in (skip or ()):
            continue
        seen.add(r[0])
        cands.append(r)
    rng.shuffle(cands)
    items: list[dict] = []
    authors: dict[str, int] = {}
    for r in cands:
        if len(items) >= n:
            break
        author = r[15] + r[16]
        if authors.get(author, 0) >= 3:  # 作家の偏りを抑える
            continue
        try:
            html = get(r[50]).decode("shift_jis", errors="replace")
        except Exception:  # noqa: BLE001
            continue
        m = re.search(r'<div class="main_text">(.*?)<div class="bibliographical_information">', html, re.S)
        if not m:
            continue
        p = _Text(block_tags=(), collect_all=True)
        p.feed(m.group(1))
        p.flush()
        body = "".join(p.blocks) or "".join(p.buf)
        paras = [x.strip() for x in body.split("\n") if x.strip()]
        chunks = [c for c in merge_blocks(paras) if ok_japanese(c) and "※" not in c and "［＃" not in c]
        if not chunks:
            continue
        text = rng.choice(chunks)
        iid = f"aozora-{r[0]}"
        authors[author] = authors.get(author, 0) + 1
        items.append({
            "id": iid, "use": "fiction", "scene": None, "text": text,
            "source": r[13], "title": f"{author}『{r[1]}』",
            "generator": "human", "generator_family": "human", "license": "Public Domain (青空文庫)",
            "split": split_of(iid, dev_ratio),
        })
        print(f"aozora {len(items)}/{n} {author} {r[1]}", file=sys.stderr)
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wiki", type=int, default=150)
    ap.add_argument("--aozora", type=int, default=150)
    ap.add_argument("--dev-ratio", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wiki-source", choices=["hf", "api"], default="hf",
                    help="hf: HF の 2023-11 ダンプ (速い)。api: 2022 年より前の版を API で取る (429 で遅い)")
    ap.add_argument("--out", default="data/human.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    existing = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                existing[d["id"]] = d
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(batch: list[dict]) -> None:
        for d in batch:
            existing.setdefault(d["id"], d)
        with out.open("w", encoding="utf-8") as f:
            for d in existing.values():
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    n_aoz = sum(1 for d in existing.values() if d["use"] == "fiction")
    n_wiki = sum(1 for d in existing.values() if d["use"] == "tech")
    if args.aozora > n_aoz:
        save(aozora_items(args.aozora - n_aoz, rng, args.dev_ratio, skip=set(existing)))
    if args.wiki > n_wiki and args.wiki_source == "hf":
        save(wiki_hf_items(args.wiki - n_wiki, rng, args.dev_ratio, skip=set(existing)))
    elif args.wiki > n_wiki:
        wiki_items(args.wiki - n_wiki, rng, args.dev_ratio, on_item=lambda d: save([d]))
    print(f"{len(existing)} items -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
