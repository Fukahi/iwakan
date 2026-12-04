"""iwakan の結果を正解 (annotations.jsonl) と突き合わせて採点する。人手は使わない。

    python scripts/eval.py data/annotations.jsonl runs/0.3.0 [runs/0.4.0 ...] --split dev --out runs/report

各 run は `iwakan check ... --out <run>/r1.jsonl` の出力フォルダ (r*.jsonl が反復) か、JSONL 1つ。
先頭の run を基準とし、2つ目以降は基準との差 (文単位の対応ありブートストラップ 95% 区間) も出す。

指標
- neg_fp_per_1k: 人間文 (陰性) での指摘数 / 1000字。低いほどよい
- neg_flag_rate: 人間文のうち1件でも指摘された割合
- inj_recall_macro: 注入した不自然さを拾えた割合を分類ごとに出して平均 (位置の一致のみ、分類は問わない)
- inj_cat_acc: 拾えた注入のうち分類も一致した割合
- spec_ok: 仕様遵守率 (位置と引用の一致、分類が分類表にある、重さ 1..3、context なしで R1/C1 を出さない、指摘の長さ ≤ --max-span)
- count_ratio: 指摘総数 / 基準の指摘総数 (0.7〜1.4 を外れたら注意)
位置の一致: 1字以上重なり、重なりが短い方の 50% 以上。
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TAXONOMY = {c["id"] for c in yaml.safe_load((ROOT / "src/iwakan/resources/taxonomy.yaml").read_text(encoding="utf-8"))["categories"]}
GOAL = {"neg_fp_per_1k": ("<=", 0.5), "inj_recall_macro": (">=", 0.8), "spec_ok": (">=", 1.0)}


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_run(p: Path) -> list[dict[str, dict]]:
    files = sorted(p.glob("r*.jsonl")) if p.is_dir() else [p]
    reps = []
    for f in files:
        rows = {}
        for r in load_jsonl(f):
            if r.get("id") is not None:
                rows[r["id"]] = r
        reps.append(rows)
    if not reps:
        sys.exit(f"結果がない: {p}")
    return reps


def overlap_ok(a: dict, b: dict) -> bool:
    ov = min(a["end"], b["end"]) - max(a["start"], b["start"])
    if ov < 1:
        return False
    return ov >= 0.5 * min(a["end"] - a["start"], b["end"] - b["start"])


def spec_violations(row: dict, gold: dict, max_span: int) -> list[str]:
    text, out = gold["text"], []
    for f in row.get("findings", []):
        s, e = f.get("start"), f.get("end")
        if not (isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= len(text)):
            out.append("bad_range")
            continue
        if text[s:e] != f.get("quote"):
            out.append("quote_mismatch")
        if f.get("category") not in TAXONOMY:
            out.append("unknown_category")
        if f.get("severity") not in (1, 2, 3):
            out.append("bad_severity")
        if not gold.get("scene") and f.get("category") in ("R1", "C1"):
            out.append("context_category_without_context")
        if e - s > (max_span * 2.5 if f.get("category") == "S3" else max_span):  # S3 (長すぎる一文) は文全体を引用しうる
            out.append("span_too_long")
    return out


def item_stats(gold: dict, row: dict | None, max_span: int) -> dict:
    """1文・1反復ぶんの素の数。集計はあとで足し合わせる。"""
    if row is None or row.get("error"):
        return {"error": 1}
    fs = row.get("findings", [])
    st = {"error": 0, "n_find": len(fs), "chars": len(gold["text"]), "viol": spec_violations(row, gold, max_span)}
    if gold["kind"] == "negative":
        st["neg_find"] = len(fs)
        st["neg_flag"] = int(bool(fs))
    else:
        gs = gold["findings"]  # 1か所以上。どれか1つを拾えば当たり
        hit = [f for f in fs if isinstance(f.get("start"), int) and any(overlap_ok(f, g) for g in gs)]
        src = "llm" if gold.get("annotator", "").startswith("inject:llm") else "rule"
        st["cat"] = f"{src}:{gs[0]['category']}"
        st["hit"] = int(bool(hit))
        st["cat_ok"] = int(any(f.get("category") == gs[0]["category"] for f in hit))
    st["dropped"] = row.get("meta", {}).get("dropped_findings", 0) or 0
    return st


def aggregate(per_item: dict[str, list[dict]], gold: dict[str, dict]) -> dict:
    """per_item: id -> 反復ごとの stats。反復は平均する。"""
    neg_find = neg_chars = neg_flag = neg_n = 0.0
    cat_hit: dict[str, list[float]] = {}
    cat_ok = hit_n = 0.0
    n_find = viol = n_f_total = errors = dropped = 0.0
    viol_kinds: dict[str, int] = {}
    for iid, reps in per_item.items():
        ok = [r for r in reps if not r["error"]]
        errors += len(reps) - len(ok)
        if not ok:
            continue
        k = len(ok)
        g = gold[iid]
        n_find += sum(r["n_find"] for r in ok) / k
        dropped += sum(r["dropped"] for r in ok) / k
        for r in ok:
            for v in r["viol"]:
                viol_kinds[v] = viol_kinds.get(v, 0) + 1
        viol += sum(len(r["viol"]) for r in ok) / k
        n_f_total += sum(r["n_find"] for r in ok) / k
        if g["kind"] == "negative":
            neg_find += sum(r["neg_find"] for r in ok) / k
            neg_flag += sum(r["neg_flag"] for r in ok) / k
            neg_chars += len(g["text"])
            neg_n += 1
        else:
            h = sum(r["hit"] for r in ok) / k
            cat_hit.setdefault(ok[0]["cat"], []).append(h)
            hit_n += h
            cat_ok += sum(r["cat_ok"] for r in ok) / k
    recall_by_cat = {c: round(sum(v) / len(v), 3) for c, v in sorted(cat_hit.items())}

    def macro(prefix):
        v = [x for c, x in recall_by_cat.items() if c.startswith(prefix)]
        return round(statistics.mean(v), 3) if v else None
    return {
        "neg_fp_per_1k": round(neg_find / neg_chars * 1000, 3) if neg_chars else None,
        "neg_flag_rate": round(neg_flag / neg_n, 3) if neg_n else None,
        "inj_recall_macro": round(statistics.mean(recall_by_cat.values()), 3) if recall_by_cat else None,
        "inj_recall_rule": macro("rule:"),
        "inj_recall_llm": macro("llm:"),
        "inj_recall_by_cat": recall_by_cat,
        "inj_cat_acc": round(cat_ok / hit_n, 3) if hit_n else None,
        "spec_ok": round(1 - viol / n_f_total, 4) if n_f_total else 1.0,
        "spec_violations": viol_kinds,
        "findings_total": round(n_find, 1),
        "dropped_findings": round(dropped, 1),
        "errors": int(errors),
        "n_negative": int(neg_n),
        "n_injected": int(sum(len(v) for v in cat_hit.values())),
    }


def rep_agreement(reps, ids) -> float | None:
    """反復1と2の指摘の一致率 (位置が重なる組の数 ×2 / 両方の指摘数の和)。判定の揺れの床。"""
    if len(reps) < 2:
        return None
    match = total = 0
    for iid in ids:
        a, b = reps[0].get(iid), reps[1].get(iid)
        if not a or not b or a.get("error") or b.get("error"):
            continue
        fa = [f for f in a.get("findings", []) if isinstance(f.get("start"), int)]
        fb = [f for f in b.get("findings", []) if isinstance(f.get("start"), int)]
        used = set()
        for f in fa:
            for j, g in enumerate(fb):
                if j not in used and overlap_ok(f, g):
                    used.add(j)
                    match += 1
                    break
        total += len(fa) + len(fb)
    return round(2 * match / total, 3) if total else None


def score_run(reps, gold, ids, max_span) -> tuple[dict, dict[str, list[dict]]]:
    per_item = {iid: [item_stats(gold[iid], rep.get(iid), max_span) for rep in reps] for iid in ids}
    m = aggregate(per_item, gold)
    m["rep_agreement"] = rep_agreement(reps, ids)
    return m, per_item


def bootstrap_diff(base_pi, cand_pi, gold, ids, key, n=2000, seed=0) -> tuple[float, float]:
    """文 (と、その注入版を含む元文) 単位で対応ありリサンプリングし、指標の差 (候補 - 基準) の 95% 区間を返す。"""
    groups: dict[str, list[str]] = {}
    for iid in ids:
        groups.setdefault(iid.split("+")[0], []).append(iid)
    keys = list(groups)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [rng.choice(keys) for _ in keys]
        b, c, g2 = {}, {}, {}
        for j, k in enumerate(sample):
            for iid in groups[k]:
                nid = f"{j}:{iid}"
                b[nid], c[nid], g2[nid] = base_pi[iid], cand_pi[iid], gold[iid]
        vb, vc = aggregate(b, g2)[key], aggregate(c, g2)[key]
        if vb is not None and vc is not None:
            diffs.append(vc - vb)
    diffs.sort()
    if not diffs:
        return (float("nan"), float("nan"))
    return (round(diffs[int(0.025 * len(diffs))], 3), round(diffs[int(0.975 * len(diffs)) - 1], 3))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="dev", help="dev / test / pool / all。test は data/test_log.md に記録して使う")
    ap.add_argument("--ids", help="この id 一覧 (1行1つ) に絞る。周回ごとの新しい test に使う")
    ap.add_argument("--max-span", type=int, default=80)
    ap.add_argument("--out", default=None, help="metrics.json / errors.jsonl / diff.md の出力フォルダ")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    gold = {}
    for a in load_jsonl(Path(args.annotations)):
        if a.get("annotator", "").startswith("inject:"):
            if a.get("validation", {}).get("valid") is False:
                continue  # 別モデルの A/B 確認で「元より不自然」と認められなかった注入は使わない
            gold[a["id"]] = a
    ids = [i for i, g in gold.items() if args.split == "all" or g.get("split") == args.split]
    if args.ids:
        keep = {x.strip() for x in Path(args.ids).read_text().splitlines() if x.strip()}
        ids = [i for i in ids if i.split("+")[0] in keep]
    runs = [(Path(r).name, load_run(Path(r))) for r in args.runs]
    # どの run にも結果がない文は除外する (部分実行への対策)
    ids = [i for i in ids if any(i in rep for _, reps in runs for rep in reps)]
    if not ids:
        sys.exit("採点できる文がない (--split と run の id を確認)")

    report, per = {}, {}
    for name, reps in runs:
        m, pi = score_run(reps, gold, ids, args.max_span)
        m["repeats"] = len(reps)
        report[name], per[name] = m, pi
    base = runs[0][0]
    bt = report[base]["findings_total"] or 1
    for name in report:
        report[name]["count_ratio"] = round(report[name]["findings_total"] / bt, 3)
        report[name]["goal"] = {k: (report[name][k] is not None and (report[name][k] <= v if op == "<=" else report[name][k] >= v))
                                for k, (op, v) in GOAL.items()}
    diffs = {}
    for name, _ in runs[1:]:
        diffs[name] = {k: bootstrap_diff(per[base], per[name], gold, ids, k, n=args.boot)
                       for k in ("neg_fp_per_1k", "inj_recall_macro", "inj_recall_llm", "neg_flag_rate")}
    out = {"split": args.split, "n_items": len(ids), "baseline": base, "metrics": report, "diff_ci95_vs_baseline": diffs}
    print(json.dumps(out, ensure_ascii=False, indent=1))

    if args.out:
        od = Path(args.out)
        od.mkdir(parents=True, exist_ok=True)
        (od / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        with (od / "errors.jsonl").open("w", encoding="utf-8") as fo:
            name, reps = runs[-1]
            for iid in ids:
                g, row = gold[iid], reps[0].get(iid)
                if row is None or row.get("error"):
                    continue
                if g["kind"] == "negative":
                    for f in row.get("findings", []):
                        fo.write(json.dumps({"run": name, "id": iid, "type": "FP_on_human", **{k: f.get(k) for k in ("category", "severity", "quote", "reason", "suggestion")}}, ensure_ascii=False) + "\n")
                else:
                    gf = g["findings"][0]
                    hit = [f for f in row.get("findings", []) if isinstance(f.get("start"), int)
                           and any(overlap_ok(f, x) for x in g["findings"])]
                    if not hit:
                        fo.write(json.dumps({"run": name, "id": iid, "type": "FN_injected", "gold": gf,
                                             "predicted": [{k: f.get(k) for k in ("category", "quote")} for f in row.get("findings", [])]}, ensure_ascii=False) + "\n")
                    elif not any(f.get("category") == gf["category"] for f in hit):
                        fo.write(json.dumps({"run": name, "id": iid, "type": "wrong_category", "gold": gf,
                                             "predicted": [{k: f.get(k) for k in ("category", "quote", "reason")} for f in hit]}, ensure_ascii=False) + "\n")
        lines = [f"# eval ({args.split}, {len(ids)} 文)", "", "| run | 誤検出/1000字 | 指摘された人間文 | 再現率 (全分類平均) | 規則注入 | LLM 注入 | 分類一致 | 仕様遵守 | 指摘数比 |", "|---|---|---|---|---|---|---|---|---|"]
        for name, m in report.items():
            lines.append(f"| {name} | {m['neg_fp_per_1k']} | {m['neg_flag_rate']} | {m['inj_recall_macro']} | {m['inj_recall_rule']} | {m['inj_recall_llm']} | {m['inj_cat_acc']} | {m['spec_ok']} | {m['count_ratio']} |")
        for name, d in diffs.items():
            lines += ["", f"## {name} − {base} (95% 区間)", *[f"- {k}: {v}" for k, v in d.items()]]
        (od / "diff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
