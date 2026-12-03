"""iwakan rules: check の結果を集計して書き方ルールを作る。"""
import json

from iwakan import cli
from iwakan.rules import build_rules, iter_results


def F(quote, cat, sug="", sev=2, conf=0.8):
    return {"start": 0, "end": len(quote), "quote": quote, "category": cat, "severity": sev, "reason": "r",
            "suggestion": sug, "confidence": conf}


def R(*findings):
    return {"text": "x", "length": 100, "findings": list(findings), "summary": {}, "meta": {"judge": "t"}}


RESULTS = [
    R(F("出し直しました", "L1", "再デプロイしました"), F("直して", "L1", "修正して", sev=1)),
    R(F("出し直しました", "L1", "再デプロイしました"), F("おっしゃられた", "R2", "おっしゃった")),
    R(F("出し直し ました", "L1", "再デプロイしました"), F("**結論：**", "D4", "", conf=0.3)),
    R(),
]


def test_counts_order_and_rule_text():
    rs = build_rules(RESULTS)
    assert (rs.texts, rs.findings, rs.skipped_rows) == (4, 6, 0)
    assert [r.id for r in rs.rules] == ["L1", "R2", "D4"]  # 件数の多い順、同数なら重さの平均が高い順
    l1 = rs.rules[0]
    assert l1.count == 4 and l1.texts == 3
    assert l1.rule.startswith("技術用語は、その分野の標準の用語を使う")
    # 空白の違う引用は同じ言い回しとして数える
    assert l1.top_quotes[0] == {"quote": "出し直しました", "count": 3}
    assert [(e.bad, e.good, e.count) for e in l1.examples] == [("出し直しました", "再デプロイしました", 3), ("直して", "修正して", 1)]
    assert l1.avg_severity == 1.75 and l1.avg_confidence == 0.8


def test_filters():
    assert [r.id for r in build_rules(RESULTS, min_count=2).rules] == ["L1"]
    assert [r.id for r in build_rules(RESULTS, top=1).rules] == ["L1"]
    assert "D4" not in [r.id for r in build_rules(RESULTS, min_confidence=0.5).rules]
    assert build_rules(RESULTS, min_severity=2).rules[0].count == 3
    assert len(build_rules(RESULTS, examples=1).rules[0].examples) == 1


def test_unknown_category_and_markdown():
    rs = build_rules([R(F("何か", "X9"))])
    assert rs.rules[0].rule == "分類 X9 の指摘を避ける。"
    md = build_rules(RESULTS).to_markdown()
    assert md.startswith("## 日本語の書き方\n")
    assert "- **技術用語は、その分野の標準の用語を使う。日常語に言い換えない。** (L1 技術用語の平易化しすぎ、4件)" in md
    assert "  - 「出し直しました」→ 「再デプロイしました」" in md
    assert "  - 「**結論：**」→ (削除)" in md


def test_reads_files_and_dirs(tmp_path):
    (tmp_path / "a.jsonl").write_text(
        "\n".join([json.dumps(RESULTS[0], ensure_ascii=False), json.dumps({"index": 1, "error": "x"}), "{壊れた行"]),
        encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps(RESULTS[1], ensure_ascii=False), encoding="utf-8")
    sub = tmp_path / "replay"
    sub.mkdir()
    # リプレイの応答は check の結果ではないので数えない
    (sub / "k.response.json").write_text(json.dumps({"findings": [F("出し直しました", "L1")]}), encoding="utf-8")
    rs = build_rules(iter_results([tmp_path]))
    assert (rs.texts, rs.findings, rs.skipped_rows) == (2, 4, 2)


def test_cli_rules_from_check_output(tmp_path, capsys):
    text = "ご質問ありがとうございます。指摘を直して、dev に出し直しました。お役に立てれば幸いです。"
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps({"text": text}, ensure_ascii=False) for _ in range(3)), encoding="utf-8")
    report = tmp_path / "report.jsonl"
    assert cli.main(["check", str(src), "--model", "mock", "--out", str(report)]) == 0
    capsys.readouterr()
    assert cli.main(["rules", str(report), "--min-count", "3"]) == 0
    out, err = capsys.readouterr()
    assert "## 日本語の書き方" in out and "再デプロイ" in out
    assert "3件の文" in err
    out_json = tmp_path / "rules.json"
    assert cli.main(["rules", str(report), "--format", "json", "--top", "1", "--out", str(out_json)]) == 0
    d = json.loads(out_json.read_text(encoding="utf-8"))
    assert d["texts"] == 3 and len(d["rules"]) == 1 and d["rules"][0]["count"] == 3
