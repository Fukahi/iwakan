"""リプレイ用フォルダの *.prompt.json を、任意のコマンド (CLI のモデルなど) に渡して応答を作る。

使い方:
    python scripts/replay_with_command.py <フォルダ> --cmd "<コマンド>"

各プロンプトを1つのテキストにまとめてコマンドの標準入力に渡し、標準出力から JSON を読み取って
<キー>.response.json に保存する。応答がすでにあるプロンプトは飛ばす。
JSON として読めなければ1回だけ再試行し、それでもだめなら <キー>.error.txt に出力を残して次へ進む。
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iwakan.providers._http import parse_json_lenient  # noqa: E402
from iwakan.providers.agy import render_prompt  # noqa: E402



def render(prompt: dict) -> str:
    return render_prompt(prompt["messages"], prompt["schema"])


def run(cmd: list[str], text: str, timeout: int) -> str:
    r = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"終了コード {r.returncode}: {r.stderr[-500:]}")
    return r.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--cmd", required=True, help="プロンプトを標準入力で受け取り、回答を標準出力に出すコマンド")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--concurrency", type=int, default=1, help="同時に動かすコマンドの数")
    a = ap.parse_args()
    cmd = shlex.split(a.cmd)

    def one(p: Path) -> bool:
        out = p.with_name(p.name.replace(".prompt.json", ".response.json"))
        text = render(json.loads(p.read_text(encoding="utf-8")))
        raw, err = "", ""
        for attempt in range(2):
            try:
                raw = run(cmd, text if attempt == 0 else text + "\n\nJSON 1つだけを出力してください。", a.timeout)
                data = parse_json_lenient(raw)
                if not isinstance(data, dict):
                    raise ValueError("JSON オブジェクトではない")
                out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
                return True
            except Exception as e:  # noqa: BLE001
                err = f"{e}\n---\n{raw}"
        p.with_name(p.name.replace(".prompt.json", ".error.txt")).write_text(err, encoding="utf-8")
        return False

    todo = [p for p in sorted(Path(a.folder).glob("*.prompt.json"))
            if not p.with_name(p.name.replace(".prompt.json", ".response.json")).exists()]
    with ThreadPoolExecutor(max(1, a.concurrency)) as ex:
        results = list(ex.map(one, todo))
    done, failed = sum(results), len(results) - sum(results)
    print(f"応答を作成: {done}件、失敗: {failed}件", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
