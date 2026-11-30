"""Serve a local, read-only dashboard for a unified paired-image queue."""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from scripts._paired_dashboard import snapshot

ASSETS = Path(__file__).with_name("paired_dashboard")
ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


def create_server(root, port=8765):
    """Bind only loopback; the selected root is never accepted from an HTTP request."""
    root = Path(root).resolve()
    cache, lock = {}, threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Polling should not fill background logs with one access line per refresh.
            pass

        def respond(self, code, body, content_type="text/plain; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            )
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        def do_GET(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            # A tunnel may choose a different client-side port from the server port.
            if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host) or (
                origin and origin != f"http://{host}"
            ):
                self.respond(403, b"Use a localhost port forward, not a public proxy.")
                return
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                self.respond(403, b"Cross-site requests are not supported.")
                return
            path = urlsplit(self.path).path
            if path in ROUTES:
                name, mime = ROUTES[path]
                self.respond(200, (ASSETS / name).read_bytes(), mime)
            elif path == "/api/status":
                with lock:
                    if time.monotonic() >= cache.get("expires", 0):
                        cache["body"] = json.dumps(snapshot(root), allow_nan=False).encode()
                        cache["expires"] = time.monotonic() + 5
                    body = cache["body"]
                self.respond(200, body, "application/json; charset=utf-8")
            else:
                self.respond(404, b"Not found")

        def do_POST(self):
            self.respond(405, b"Read-only dashboard. No training or filesystem actions.")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="unified queue output root")
    parser.add_argument(
        "--port", type=int, default=8765, help="local port; forward this port in VS Code"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    try:
        server = create_server(args.root, args.port)
    except OSError as exc:
        parser.error(f"Cannot open local dashboard: {exc}. Try a different --port.")
    with server:
        print(f"Read-only dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Queue root: {args.root.resolve()}", flush=True)
        print(
            "Use a localhost SSH/VS Code port forward. Ctrl-C closes only this viewer.", flush=True
        )
        with suppress(KeyboardInterrupt):
            server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
