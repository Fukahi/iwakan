import json

from iwakan import cli
from iwakan.cost import estimate, estimate_tokens
from iwakan.schema import RESULT_JSON_SCHEMA
from iwakan.taxonomy import load_taxonomy

TECH = "ご質問ありがとうございます。指摘を直して、dev に出し直しました。お役に立てれば幸いです。"


def test_taxonomy_has_14_categories_with_examples():
    tax = load_taxonomy()
    assert tax.version == "0.1"
    assert tax.ids == ["L1", "L2", "L3", "L4", "S1", "S2", "S3", "R1", "R2", "C1", "D1", "D2", "D3", "D4"]
    assert all(c.examples and c.definition for c in tax.categories)
    assert {c.id for c in tax.categories if c.needs_context} == {"R1", "C1"}
    assert set(tax.uses) == {"chat", "fiction", "tech"}


def test_custom_taxonomy_disable(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text(
        "version: my-1\ncategories:\n  - {id: L1, name: a, definition: b}\n  - {id: X1, name: c, definition: d, enabled: false}\n",
        encoding="utf-8",
    )
    tax = load_taxonomy(p)
    active, skipped = tax.active()
    assert [c.id for c in active] == ["L1"] and skipped == {"X1": "disabled"}


def _validate(d, schema=RESULT_JSON_SCHEMA):
    """jsonschema なしで、必須キーと型だけを確かめる。"""
    for k in schema["required"]:
        assert k in d, k
    for f in d["findings"]:
        for k in schema["properties"]["findings"]["items"]["required"]:
            assert k in f, k
        assert 1 <= f["severity"] <= 3


def test_cli_check_json(capsys):
    rc = cli.main(["check", TECH, "--model", "mock", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    _validate(out)
    assert {f["category"] for f in out["findings"]} == {"D1", "L1", "D3"}
    for f in out["findings"]:
        assert TECH[f["start"]:f["end"]] == f["quote"]


def test_cli_check_terminal_and_fail_on(capsys):
    rc = cli.main(["check", TECH, "--model", "mock", "--fail-on", "2"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "【出し直しました】" in out and "再デプロイ" in out
    rc = cli.main(["check", "自然な文です。", "--model", "mock", "--fail-on", "2"])
    assert rc == 0 and "指摘はありません" in capsys.readouterr().out


def test_cli_check_file_and_stdin(tmp_path, capsys, monkeypatch):
    f = tmp_path / "reply.txt"
    f.write_text(TECH, encoding="utf-8")
    assert cli.main(["check", str(f), "--model", "mock", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["length"] == len(TECH)
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(TECH + "\n"))
    assert cli.main(["check", "-", "--model", "mock", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["length"] == len(TECH)


def test_cli_batch_jsonl(tmp_path, capsys):
    src = tmp_path / "outputs.jsonl"
    rows = [
        {"id": "a", "text": TECH, "scene": "技術報告"},
        {"id": "b", "text": "自然な文です。", "scene": "雑談"},
    ]
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    out = tmp_path / "report.jsonl"
    rc = cli.main(["check", str(src), "--field", "text", "--context-field", "scene", "--out", str(out),
                   "--concurrency", "2", "--model", "mock"])
    assert rc == 0
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [x["id"] for x in lines] == ["a", "b"]
    assert lines[0]["context"] == "技術報告" and lines[0]["summary"]["count"] == 3
    assert "2件を診断しました" in capsys.readouterr().err


def test_cli_compare(capsys):
    rc = cli.main(["compare", "お役に立てれば幸いです。以上です。", "以上です。", "--model", "mock", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert rc == 0 and d["winner"] == "b"


def test_cli_taxonomy(capsys):
    assert cli.main(["taxonomy", "--use", "tech"]) == 0
    out = capsys.readouterr().out
    assert "L1  技術用語の平易化しすぎ" in out and "tech では無効" in out


def test_cli_max_cost(capsys):
    rc = cli.main(["check", TECH, "--model", "mock", "--max-cost", "1"])
    assert rc == 2 and "単価" in capsys.readouterr().err
    rc = cli.main(["check", TECH, "--model", "mock", "--max-cost", "0.000001", "--price-in", "3", "--price-out", "15"])
    assert rc == 2 and "上限" in capsys.readouterr().err
    rc = cli.main(["check", TECH, "--model", "mock", "--max-cost", "1", "--price-in", "3", "--price-out", "15"])
    assert rc == 0


def test_cli_no_key_message(capsys):
    rc = cli.main(["check", TECH])
    assert rc == 2 and "APIキーが見つかりません" in capsys.readouterr().err


def test_estimate_numbers():
    assert estimate_tokens("あ" * 400) == 500
    e = estimate(["あ" * 400] * 10, price_in=1.0, price_out=4.0)
    assert e.calls == 10 and e.output_tokens == 3000
    assert 2500 < e.fixed_tokens_per_call < 4500  # 目安 約3,000
    assert e.cost_usd is not None and e.cost_usd > 0
    e3 = estimate(["あ" * 400], judges=3)
    assert e3.calls == 3 and e3.cost_usd is None
