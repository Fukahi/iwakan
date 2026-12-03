"""簡易版のファイルを、CLI のプロンプトと分類表から作り直す。

    python scripts/build_lite.py

lite/prompt.md (チャットの指示欄に貼るプロンプト) と lite/skill/iwakan-lite/criteria.md (スキルの判定基準) を書き出す。
プロンプトか分類表を変えたら実行する。tests/test_lite.py が食い違いを検出する。
"""
from pathlib import Path

from iwakan.lite import build_criteria, build_prompt

ROOT = Path(__file__).resolve().parent.parent
TARGETS = {
    ROOT / "lite" / "prompt.md": build_prompt,
    ROOT / "lite" / "skill" / "iwakan-lite" / "criteria.md": build_criteria,
}

if __name__ == "__main__":
    for path, build in TARGETS.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(build(), encoding="utf-8")
        print(f"書き出しました: {path.relative_to(ROOT)}")
