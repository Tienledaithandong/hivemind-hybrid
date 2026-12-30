"""Serve the interactive bee/nest simulator in the browser.

Run ``python scripts/serve_sim.py`` and open http://localhost:8765. Only the
standard library is used for the web layer; the simulation is the same
:class:`hivemind.population.Population` as in the experiments.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from hivemind.sim_service import SimulationService

APP_DIR = Path(__file__).resolve().parents[1] / "app"
MAX_BODY = 1 << 16


class Handler(BaseHTTPRequestHandler):
    """Static page plus a tiny JSON API."""

    service = SimulationService()

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: object) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        """Serve the page and the form description."""
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            page = (APP_DIR / "index.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
        elif path == "/api/meta":
            self._json(200, self.service.meta())
        else:
            self._json(404, {"error": "không tìm thấy"})

    def do_POST(self) -> None:  # noqa: N802 (http.server naming)
        """Reset, step forward or step back."""
        length = min(int(self.headers.get("Content-Length") or 0), MAX_BODY)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/reset":
                result = self.service.reset(payload)
            elif self.path == "/api/forward":
                result = self.service.forward()
            elif self.path == "/api/back":
                result = self.service.back()
            else:
                self._json(404, {"error": "không tìm thấy"})
                return
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})
            return
        self._json(200, result)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the console quiet."""


def main() -> None:
    """Parse arguments and serve until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Mô phỏng chạy tại http://{args.host}:{args.port} (Ctrl+C để dừng)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
