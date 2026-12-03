"""簡易版: 生成したファイルが CLI のプロンプトと分類表と一致するか、引用の確認スクリプトが動くか。"""
import json
import subprocess
import sys
from pathlib import Path

from iwakan.lite import build_criteria, build_prompt
from iwakan.prompt import DEFAULT_PROMPT_VERSION
from iwakan.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "lite" / "skill" / "iwakan-lite"


def test_generated_files_are_up_to_date():
    # 食い違ったら python scripts/build_lite.py を実行する
    assert (ROOT / "lite" / "prompt.md").read_text(encoding="utf-8") == build_prompt()
    assert (SKILL / "criteria.md").read_text(encoding="utf-8") == build_criteria()


def test_prompt_uses_cli_criteria():
    p = build_prompt()
    assert DEFAULT_PROMPT_VERSION in p
    for c in load_taxonomy().categories:
        if c.enabled:
            assert f"- {c.id} {c.name}: {c.definition}" in p
    assert "方言・話し言葉・キャラクターの口調" in p or "方言・話し言葉・キャラクターの口癖" in p
    assert "一字一句そのまま引用" in p and "含まれていない指摘は出しません" in p
    assert "iwakan CLI" in p
    assert "{" not in p.replace('{"findings"', "").replace('{"quote"', "")  # 置き換え忘れがない


def test_skill_frontmatter():
    head = (SKILL / "SKILL.md").read_text(encoding="utf-8").split("---")[1]
    assert "name: iwakan-lite" in head and "description:" in head


def _verify(tmp_path, text, findings):
    t = tmp_path / "t.txt"
    t.write_text(text, encoding="utf-8")
    f = tmp_path / "f.json"
    f.write_text(json.dumps({"findings": findings}, ensure_ascii=False), encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(SKILL / "verify_quotes.py"), str(t), str(f)], capture_output=True, text=True)
    return r.returncode, json.loads(r.stdout)


def test_verify_quotes_finds_and_drops(tmp_path):
    text = "指摘を直して、dev に出し直しました。"
    rc, out = _verify(tmp_path, text, [{"quote": "出し直しました"}, {"quote": "再デプロイしました"}])
    assert rc == 1
    assert out["found"][0]["start"] == text.index("出し直しました")
    assert out["not_found"][0]["quote"] == "再デプロイしました"


def test_verify_quotes_marks_repeated_phrase(tmp_path):
    rc, out = _verify(tmp_path, "話を盛る。また話を盛る。", [{"quote": "話を盛る"}, {"quote": "話を盛る"}])
    assert rc == 0 and [x["start"] for x in out["found"]] == [0, 7] and out["found"][0]["occurrences"] == 2
