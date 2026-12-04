"""A tiny relay for ESPN's public JSON, for a host ESPN refuses directly.

GET /<path>?<query> with the right X-Relay-Key header is fetched from
https://site.api.espn.com/<path>?<query> and handed back as it came (status, type,
compressed body). Nothing else is reachable through it. Standard library only.
"""

import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "https://site.api.espn.com"
KEY = os.environ.get("RELAY_KEY", "")
PASS_ON = ("Content-Type", "Content-Encoding", "Cache-Control")


class Relay(BaseHTTPRequestHandler):
    def do_GET(self):
        if not KEY or self.headers.get("X-Relay-Key") != KEY:
            return self._answer(401, b"key required")
        if not self.path.startswith("/apis/"):
            return self._answer(404, b"not relayed")
        request = urllib.request.Request(
            UPSTREAM + self.path,
            headers={
                "User-Agent": self.headers.get("User-Agent") or "Mozilla/5.0",
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=25) as upstream:
                status, headers, body = upstream.status, upstream.headers, upstream.read()
        except urllib.error.HTTPError as refused:
            status, headers, body = refused.code, refused.headers, refused.read()
        except Exception as failed:
            return self._answer(502, str(failed).encode()[:200])
        self._answer(status, body, {k: headers[k] for k in PASS_ON if headers.get(k)})

    def _answer(self, status, body, headers=None):
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("", int(os.environ.get("PORT", "8080"))), Relay).serve_forever()
