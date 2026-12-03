"""接続の再利用 (Keep-Alive)。標準ライブラリだけで、ローカルのサーバーに対して確かめる。"""
from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from iwakan.providers import _http


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    connections: list = []
    status = 200

    def setup(self):
        super().setup()
        _Handler.connections.append(self.client_address)

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(n))
        out = json.dumps({"echo": body}).encode()
        self.send_response(_Handler.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(_http, "_uses_proxy", lambda parts: False)
    _Handler.connections, _Handler.status = [], 200
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1/x"
    _http.close_idle()
    srv.shutdown()
    srv.server_close()


def test_connection_is_reused(server):
    for i in range(3):
        assert _http.post_json(server, {"i": i}) == {"echo": {"i": i}}
    assert len(_Handler.connections) == 1


def test_stale_connection_is_retried_once(server):
    _http.post_json(server, {"i": 0})
    for idle in _http._pool.values():  # 相手が閉じた接続を装う
        for c in idle:
            c.sock.shutdown(socket.SHUT_RDWR)
    assert _http.post_json(server, {"i": 1}) == {"echo": {"i": 1}}
    assert len(_Handler.connections) == 2


def test_http_errors_keep_the_urlopen_contract(server):
    _Handler.status = 400
    with pytest.raises(_http.HTTPError) as e:
        _http.post_json(server, {"i": 0}, retries=0)
    assert e.value.status == 400 and "echo" in e.value.body


def test_proxy_or_switch_falls_back_to_urlopen(monkeypatch):
    seen = []

    class _R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true}'

    monkeypatch.setattr(_http.urllib.request, "urlopen", lambda req, timeout=None: seen.append(req) or _R())
    monkeypatch.setattr(_http, "_uses_proxy", lambda parts: True)
    assert _http.post_json("https://example.invalid/v1", {}) == {"ok": True}
    monkeypatch.setattr(_http, "_uses_proxy", lambda parts: False)
    monkeypatch.setenv("IWAKAN_KEEP_ALIVE", "0")
    assert _http.post_json("https://example.invalid/v1", {}) == {"ok": True}
    assert len(seen) == 2
