import json

from iwakan.cli import main
from iwakan.providers import MockProvider
from iwakan.unfold import split_sentences, unfold

TEXT = "結果が出ました。\n| a | b |\n**数え方**\n- 補う箇所は 3 件でした。\n以上です。"


def test_split_positions():
    ss = split_sentences(TEXT)
    assert [s.text for s in ss] == ["結果が出ました。", "| a | b |", "**数え方**", "- 補う箇所は 3 件でした。", "以上です。"]
    for s in ss:
        assert TEXT[s.start:s.end] == s.text


def test_unfold_ranks_and_skips_structure():
    long = "先ほど Claude（Opus）に、あなたの文章を一文ずつ採点させた結果が、ようやく出ました。"
    p = MockProvider(responses=[
        {"text": "書き直し全文"},
        {"map": [{"n": 1, "part": long}, {"n": 2, "part": "表" * 100},
                 {"n": 4, "part": "読む人が自分で補わなければならない箇所は、全部で 3 件ありました。"},
                 {"n": 5, "part": "以上です。"}]},
    ])
    r = unfold(p, TEXT, min_ratio=2.0, min_chars=5)
    qs = [f.quote for f in r.findings]
    assert "| a | b |" not in qs  # 表の行は指摘しない
    assert "以上です。" not in qs  # 短い文は指摘しない
    assert qs[0] == "- 補う箇所は 3 件でした。" or qs[0] == "結果が出ました。"
    assert all(TEXT[f.start:f.end] == f.quote for f in r.findings)
    assert r.findings == sorted(r.findings, key=lambda f: -f.ratio)
    assert r.mapped == 4


def test_cli_unfold_replay(tmp_path, capsys):
    folder = tmp_path / "rp"
    rc = main(["unfold", "--text", "結果が出ました。補う箇所は 3 件でした。", "--model", f"replay:{folder}"])
    assert rc == 2  # 応答待ち
    prompts = list(folder.glob("*.prompt.json"))
    assert len(prompts) == 1
    assert "あなたが悪いと思う文体" in json.loads(prompts[0].read_text())["messages"][0]["content"]


def test_bold_only_line_is_skipped():
    p = MockProvider(responses=[{"text": "x"}, {"map": [{"n": 1, "part": "見出し" * 30}]}])
    r = unfold(p, "**主題はそれているか**", min_ratio=1.0, min_chars=1)
    assert r.findings == []


def test_pairs_keep_every_sentence():
    p = MockProvider(responses=[{"text": "x"}, {"map": [{"n": 1, "part": "結果が、ようやく出ました。"}]}])
    r = unfold(p, "結果が出ました。以上です。", min_ratio=5.0, min_chars=1)
    assert [x.quote for x in r.pairs] == ["結果が出ました。", "以上です。"]
    assert r.pairs[0].ratio == round(len("結果が、ようやく出ました。") / len("結果が出ました。"), 2)
    assert r.pairs[1].ratio is None and r.findings == []
    assert len(r.to_dict()["pairs"]) == 2
