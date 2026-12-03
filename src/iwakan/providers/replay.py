"""手動・リプレイ型のプロバイダ (--model replay:<フォルダ>)。

APIを使わず、人や別のエージェントがジャッジ役をするための接続先。
1回目の実行では、ジャッジに送る内容を <フォルダ>/<キー>.prompt.json に書き出して止まる。
<フォルダ>/<キー>.response.json に応答 (スキーマどおりの JSON) を置いてから再実行すると、それを読み込む。
キーはメッセージとスキーマのハッシュなので、同じ入力なら同じファイルが使われる。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .base import Messages, Provider, ProviderError


class PendingResponses(ProviderError):
    """応答ファイルがまだない。"""


class ReplayProvider(Provider):
    name = "replay"

    def __init__(self, folder: str, model: str = "manual"):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model = model

    @property
    def params(self) -> dict:
        return {"temperature": 0, "folder": str(self.folder.resolve())}

    @staticmethod
    def key(messages: Messages, schema: dict) -> str:
        blob = json.dumps({"messages": messages, "schema": schema}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def complete(self, messages: Messages, schema: dict, *, schema_name: str = "result") -> dict:
        k = self.key(messages, schema)
        resp = self.folder / f"{k}.response.json"
        if resp.exists():
            out = json.loads(resp.read_text(encoding="utf-8"))
            if not isinstance(out, dict):
                raise ProviderError(f"{resp.name} が JSON オブジェクトではありません")
            return out
        prompt = self.folder / f"{k}.prompt.json"
        prompt.write_text(
            json.dumps({"schema_name": schema_name, "schema": schema, "messages": messages}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raise PendingResponses(f"応答待ちです: {prompt} に対する応答を {resp.name} に置いてから再実行してください")
