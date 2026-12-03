"""手元に立てた OpenAI 互換サーバーで、HTTP 経由の流れを通しで確かめる (外部には送らない)。"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from iwakan import cli


class _Handler(BaseHTTPRequestHandler):
    received: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        _Handler.received.append(body)
        if "response_format" in body:  # このサーバーは構造化出力に対応していない、という想定
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "response_format is not supported"}')
            return
        findings = {"findings": [{"quote": "出し直しました", "category": "L1", "severity": 2,
                                  "reason": "「再デプロイ」が標準の用語。", "suggestion": "再デプロイしました",
                                  "confidence": 0.9}]}
        data = json.dumps({"choices": [{"message": {"content": json.dumps(findings, ensure_ascii=False)}}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data.encode("utf-8"))

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    _Handler.received = []
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_local_openai_compatible_server(server, capsys):
    text = "指摘を直して、dev に出し直しました。"
    rc = cli.main(["check", text, "--base-url", server, "--model", "local-model", "--json", "--no-cache"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    (f,) = out["findings"]
    assert text[f["start"]:f["end"]] == "出し直しました"
    assert out["meta"]["judge"] == "openai-compat:local-model"
    # 構造化出力を断られたあと、response_format なしで送り直している
    assert "response_format" in _Handler.received[0]
    assert "response_format" not in _Handler.received[-1]
    assert _Handler.received[-1]["temperature"] == 0
