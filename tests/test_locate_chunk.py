from iwakan.chunk import split
from iwakan.locate import locate


def test_exact():
    t = "あなたの帰りが遅かったため、私は少し心配していました。"
    s, e = locate(t, "私は")
    assert t[s:e] == "私は" and (s, e) == (14, 16)


def test_repeated_quote_uses_next_occurrence():
    t = "私はそう思う。私はそう思う。"
    first = locate(t, "私は")
    second = locate(t, "私は", {first})
    assert first == (0, 2) and second == (7, 9)


def test_normalized_width_and_spaces():
    t = "ＡＰＩキーを 設定 して、devに出し直しました。"
    s, e = locate(t, "APIキーを設定")
    assert t[s:e] == "ＡＰＩキーを 設定"


def test_not_found_returns_none():
    assert locate("本文です。", "存在しない") is None
    assert locate("本文です。", "") is None


def test_astral_chars_count_as_one_codepoint():
    t = "𠮷野家で🍜を食べた。私は満足した。"
    s, e = locate(t, "私は")
    assert t[s:e] == "私は"
    assert s == len("𠮷野家で🍜を食べた。")


def test_short_text_single_chunk():
    cs = split("短い文。")
    assert len(cs) == 1 and cs[0].prev_paragraph is None


def test_split_by_paragraph_and_reassemble():
    paras = [("段落%d。" % i) + "あ" * 700 for i in range(6)]
    text = "\n\n".join(paras)
    cs = split(text, 2000)
    assert len(cs) > 1
    assert "".join(c.text for c in cs) == text
    for c in cs:
        assert len(c.text) <= 2000
        assert text[c.start:c.end] == c.text
    assert cs[0].prev_paragraph is None
    assert all(c.prev_paragraph for c in cs[1:])


def test_split_long_paragraph_by_sentence():
    text = "これは文です。" * 600  # 4200字、段落の区切りなし
    cs = split(text, 2000)
    assert "".join(c.text for c in cs) == text
    assert all(len(c.text) <= 2000 for c in cs)
    assert all(c.text.endswith("。") for c in cs)


def test_split_no_punctuation_hard_cut():
    text = "あ" * 4500
    cs = split(text, 2000)
    assert [len(c.text) for c in cs] == [2000, 2000, 500]
