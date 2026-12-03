"""agy CLI 経由の判定役。偽の agy コマンドで、送る内容と結果の位置を確かめる (本物の agy は呼ばない)。"""
import json
import sys

import pytest

from iwakan import cli
from iwakan.prompt import DEFAULT_PROMPT_VERSION
from iwakan.providers import AgyProvider, ProviderError, make_provider

# xhigh の判定役が実際に返した指摘をそのまま使う。
# 「考え。」は関西弁の命令形で自然なので、C1 の指摘は誤検出とみられる (既知の誤検出の例)。
SCENE = "キャラクター会話。話し手は幼なじみの大学生、一人称「あたし」、関西弁の世話焼き。幼なじみへの返信。"
TEXT = ("ちょっと、なにしとんの！まあ過ぎてしもたもんはしゃあない、まだ間に合うかもしれんやん。まず締め切りがいつなんか確認し。"
        "今日中なら、完璧目指さんと、とにかく最後まで書き切ることだけ考え。構成だけ先に決めて、一気に書くんやで。"
        "ほら、ぼーっとしてへんで、はよ始めよ！")
ANSWER = {"findings": [
    {"quote": "過ぎてしもたもんはしゃあない", "category": "L3", "severity": 2, "reason": "r", "suggestion": "忘れてたもんはしゃあない",
     "confidence": 0.7},
    {"quote": "書き切ることだけ考え。", "category": "C1", "severity": 2, "reason": "r", "suggestion": "書き切ることだけ考えや。",
     "confidence": 0.6},
    {"quote": "ぼーっとしてへんで", "category": "C1", "severity": 2, "reason": "r", "suggestion": "ぼーっとしてんと",
     "confidence": 0.6},
]}


@pytest.fixture
def fake_agy(tmp_path, monkeypatch):
    """引数を記録して、決まった JSON (前置き付き) を返す偽の agy。"""
    log = tmp_path / "args.json"
    script = tmp_path / "agy.py"
    script.write_text(
        "import json, sys\n"
        f"json.dump(sys.argv[1:], open({str(log)!r}, 'w'), ensure_ascii=False)\n"
        f"print('判定結果です。')\nprint(json.dumps({ANSWER!r}, ensure_ascii=False))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("IWAKAN_AGY_COMMAND", f"{sys.executable} {script}")
    return log


def test_default_judge_is_agy_gemini_medium(fake_agy):
    p = make_provider()
    assert isinstance(p, AgyProvider) and p.label == "agy:gemini-4-neon-medium"


def test_agy_check_positions(fake_agy, capsys):
    rc = cli.main(["check", TEXT, "--context", SCENE, "--json", "--no-cache"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["meta"]["judge"] == "agy:gemini-4-neon-medium"
    assert out["meta"]["prompt_version"] == DEFAULT_PROMPT_VERSION == "0.3.0"
    assert [f["category"] for f in out["findings"]] == ["L3", "C1", "C1"]
    assert all(TEXT[f["start"]:f["end"]] == f["quote"] for f in out["findings"])
    args = json.loads(fake_agy.read_text(encoding="utf-8"))
    assert args[:3] == ["--model", "gemini-4-neon-medium", "-p"]
    prompt = args[3]
    assert "書き言葉（小説・報告書など）として定着した表現か" in prompt  # 0.2.0 で足した段落
    assert "方言・話し言葉・キャラクターの口癖" in prompt  # 0.3.0 で足した段落
    assert prompt.count('"additionalProperties"') == 2  # スキーマ (中に2か所) は1回だけ載せる
    assert SCENE in prompt and TEXT in prompt and '"findings"' in prompt


def test_agy_missing_command():
    with pytest.raises(ProviderError, match="agy コマンドが見つかりません"):
        make_provider("agy:gemini-4-neon-xhigh")
