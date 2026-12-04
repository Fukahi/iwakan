"""続きの対 (scripts/build_pairs.py) の判定結果を採点する。人手なし。

同じ冒頭から、人間の続きと LLM の続きを判定させ、続きの範囲 (cont_start 以降) の指摘だけを数える。
「LLM が普通に書いた文に、人間の文より多く指摘するか」を見る。

    python scripts/pair_eval.py data/pairs.jsonl opus=runs/p1/opus.jsonl sonnet=runs/p1/sonnet.jsonl --out runs/p1/report.json

指標 (判定役 × 書き手 ごと)
- density: 続き 1,000字あたりの指摘数 (全指摘 / 重さ2以上)
- flagged: 続きに1件以上の指摘がある割合
- win_rate: 対ごとに LLM の続きの密度が人間の続きより高い割合 (同点は 0.5)。0.5 なら区別できていない
- diff_ci95: 対ごとの密度差 (LLM − 人間) の平均と、ブートストラップの 95% 区間
- by_category: 分類ごとの 1,000字あたりの指摘数
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def cont_findings(row: dict, cont_start: int, min_sev: int = 1) -> list[dict]:
    return [f for f in row.get("findings", [])
            if isinstance(f.get("end"), int) and f["end"] > cont_start and (f.get("severity") or 1) >= min_sev]


def boot_ci(xs: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    ms = sorted(statistics.mean(rng.choice(xs) for _ in xs) for _ in range(n))
    return round(ms[int(0.025 * n)], 2), round(ms[int(0.975 * n) - 1], 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("runs", nargs="+", help="判定役の名前=結果の JSONL")
    ap.add_argument("--out")
    args = ap.parse_args()
    items = {d["id"]: d for d in map(json.loads, Path(args.pairs).read_text(encoding="utf-8").splitlines())}
    report = {}
    for spec in args.runs:
        judge, path = spec.split("=", 1)
        res = {r["id"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()) if r.get("id")}
        # 対ごとに書き手の密度を集める
        dens: dict[str, dict[str, dict]] = defaultdict(dict)  # pair -> writer -> stats
        for iid, it in items.items():
            r = res.get(iid)
            if not r or r.get("error"):
                continue
            k = it["cont_start"]
            n = max(1, len(it["text"]) - k)
            fs = cont_findings(r, k)
            fs2 = cont_findings(r, k, 2)
            cats = defaultdict(int)
            for f in fs:
                cats[f.get("category")] += 1
            dens[it["pair"]][it["writer"]] = {"use": it["use"], "chars": n, "n": len(fs), "n2": len(fs2), "cats": cats}
        writers = sorted({w for d in dens.values() for w in d})
        jr = {}
        for use in ("all", "tech", "fiction"):
            sub = {p: d for p, d in dens.items() if "human" in d and (use == "all" or d["human"]["use"] == use)}
            u = {}
            for w in writers:
                rows = [d[w] for d in sub.values() if w in d]
                if not rows:
                    continue
                chars = sum(x["chars"] for x in rows)
                cat_tot = defaultdict(int)
                for x in rows:
                    for c, v in x["cats"].items():
                        cat_tot[c] += v
                e = {"n_texts": len(rows),
                     "density": round(sum(x["n"] for x in rows) / chars * 1000, 2),
                     "density_sev2": round(sum(x["n2"] for x in rows) / chars * 1000, 2),
                     "flagged": round(sum(1 for x in rows if x["n"]) / len(rows), 3),
                     "by_category": {c: round(v / chars * 1000, 2) for c, v in sorted(cat_tot.items(), key=lambda kv: -kv[1])}}
                if w != "human":
                    for key, nk in (("", "n"), ("_sev2", "n2")):
                        diffs, wins = [], []
                        for d in sub.values():
                            if w in d:
                                a = d[w][nk] / d[w]["chars"] * 1000
                                h = d["human"][nk] / d["human"]["chars"] * 1000
                                diffs.append(a - h)
                                wins.append(1.0 if a > h else 0.5 if a == h else 0.0)
                        e["win_rate" + key] = round(statistics.mean(wins), 3)
                        e["diff_mean" + key] = round(statistics.mean(diffs), 2)
                        e["diff_ci95" + key] = boot_ci(diffs)
                u[w] = e
            jr[use] = u
        report[judge] = jr
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
