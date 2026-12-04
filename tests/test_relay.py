from __future__ import annotations

import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from scanner.feedgate import FeedGate

SPEC = importlib.util.spec_from_file_location(
    "relay_main", Path(__file__).parent.parent / "relay" / "main.py"
)
relay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(relay)


class FakeEspn(BaseHTTPRequestHandler):
    def do_GET(self):
        blocked = "blocked" in self.path
        body = b"denied" if blocked else b'{"path": "%s"}' % self.path.encode()
        self.send_response(403 if blocked else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_the_relay_fetches_espn_paths_for_the_key_holder_only(monkeypatch):
    upstream, upstream_url = serve(FakeEspn)
    front, front_url = serve(relay.Relay)
    monkeypatch.setattr(relay, "UPSTREAM", upstream_url)
    monkeypatch.setattr(relay, "KEY", "k1")
    try:
        with httpx.Client(trust_env=False) as client:
            path = "/apis/site/v2/sports/basketball/nba/scoreboard?dates=20261204"
            assert client.get(front_url + path).status_code == 401
            assert client.get(front_url + path, headers={"X-Relay-Key": "no"}).status_code == 401
            good = client.get(front_url + path, headers={"X-Relay-Key": "k1"})
            assert good.status_code == 200 and good.json() == {"path": path}
            assert (
                client.get(front_url + "/other", headers={"X-Relay-Key": "k1"}).status_code == 404
            )
            refused = client.get(front_url + "/apis/blocked", headers={"X-Relay-Key": "k1"})
            assert refused.status_code == 403  # ESPN's own answer is passed on as it came

            # The scanner's gate, pointed at the relay, rewrites the address and adds the key.
            gate = FeedGate("ESPN")
            gate.use_relay(front_url + "/", "k1")
            through = gate.get(client, "https://site.api.espn.com" + path)
            assert through.status_code == 200 and through.json() == {"path": path}
            gate.get(client, "https://site.api.espn.com/apis/blocked")
            assert gate.blocked_since is not None  # a refusal through the relay still counts
    finally:
        upstream.shutdown()
        front.shutdown()


def test_without_a_key_the_relay_serves_nobody(monkeypatch):
    front, front_url = serve(relay.Relay)
    monkeypatch.setattr(relay, "KEY", "")
    try:
        with httpx.Client(trust_env=False) as client:
            assert client.get(front_url + "/apis/x", headers={"X-Relay-Key": ""}).status_code == 401
    finally:
        front.shutdown()
