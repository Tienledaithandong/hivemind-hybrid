"""Vietnamese browser studio, served locally from the same Python simulator."""

import argparse
import functools
import gzip
import json
import mimetypes
import sys
import threading
import webbrowser
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "studio"
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from hivemind.simulator import (  # noqa: E402
    ALGORITHMS,
    SimulationSession,
    build_config,
    nest_qualities,
)

DEFAULTS = dict(
    n_bees=60,
    n_nests=10,
    seed=0,
    alpha=0.1,
    beta=0.05,
    gap=0.1,
    theta=0.98,
    max_steps=1500,
)
LIMITS = dict(
    n_bees=(2, 200), n_nests=(2, 12), max_steps=(10, 3000), seed=(0, 1_000_000)
)
LOCK = threading.Lock()


def encode(value):
    """Serialize finite numbers and text to compact UTF-8 JSON."""
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def run_simulation(payload):
    """Materialize one trajectory, so seeking never advances the random streams."""
    if not isinstance(payload, dict) or not isinstance(payload.get("common"), dict):
        raise ValueError("Thiếu cấu hình mô phỏng.")
    common = {**DEFAULTS, **payload["common"]}
    for name, (lo, hi) in LIMITS.items():
        if type(common[name]) is not int or not lo <= common[name] <= hi:
            raise ValueError(f"{name} phải là số nguyên từ {lo} đến {hi}.")
    method = payload.get("algorithm", "baseline")
    params = payload.get("params", {})
    if (
        not isinstance(params, dict)
        or not isinstance(method, str)
        or method not in ALGORITHMS
    ):
        raise ValueError("Thuật toán hoặc tham số chưa hợp lệ.")
    config = build_config(
        common, method, params, payload.get("preset", "evenly spaced")
    )
    sim = SimulationSession(config)
    n = config.population.size
    frames = []
    for t in range(sim.max_steps + 1):
        f = sim.forward() if t else sim.frame
        # A character per bee is sufficient for a choice among up to 12 flowers.
        # @ means the colony has not selected an arm yet.
        frames.append(
            [
                f.p_opt,
                round(f.f_ok * n),
                round(f.f_lock * n),
                f.mean_reward,
                f.nest_counts,
                f.mean_policy,
                "".join(chr(i + 65) for i in f.arms),
            ]
        )
    return {
        "frames": frames,
        "t90": sim.frame.t90,
        "q": nest_qualities(config),
        "algorithm": method,
        "config": config.to_dict(),
    }


@functools.lru_cache(maxsize=5)
def compressed(key):
    """Reuse identical requests while keeping memory use bounded."""
    return gzip.compress(encode(run_simulation(json.loads(key))), compresslevel=2)


class Handler(BaseHTTPRequestHandler):
    """Serve the simulator and its local static assets."""

    def send_data(self, status, body, typ="application/json", compressed=False):
        """Write a response with the indicated MIME type and optional gzip."""
        self.send_response(status)
        self.send_header("Content-Type", typ)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        """Serve the health check or an allowlisted file."""
        path = urlsplit(self.path).path
        if path == "/report-audit.json":
            audit = ROOT / "verification" / "report_audit.json"
            return self.send_data(
                200, audit.read_bytes() if audit.is_file() else b"null"
            )
        if path == "/health":
            return self.send_data(200, b'{"app":"HiveMind Studio"}')
        name = "index.html" if path == "/" else path.lstrip("/")
        allowed = {
            "index.html",
            "style.css",
            "app.js",
            "meadow.js",
            "results.json",
            "mark.svg",
            "fonts/BeVietnamPro-Regular.ttf",
            "fonts/BeVietnamPro-SemiBold.ttf",
        }
        f = ASSETS / name
        if name not in allowed or not f.is_file():
            return self.send_error(404)
        mime = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if name.endswith(".js"):
            mime = "text/javascript"
        if mime.startswith("text/"):
            mime += "; charset=utf-8"
        self.send_data(200, f.read_bytes(), mime)

    def do_POST(self):
        """Run a validated experiment on the local CPU."""
        if self.path != "/api/run":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("Kích thước yêu cầu không hợp lệ.")
            payload = json.loads(self.rfile.read(size))
            key = json.dumps(payload, sort_keys=True, allow_nan=False)
            with LOCK:
                data = compressed(key)
            if "gzip" in self.headers.get("Accept-Encoding", ""):
                return self.send_data(200, data, compressed=True)
            self.send_data(200, gzip.decompress(data))
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self.send_data(400, encode({"error": str(exc)}))


class LocalServer(ThreadingHTTPServer):
    """Prevent a second launcher sharing the same Windows listening port."""

    allow_reuse_address = sys.platform != "win32"


def already_running(host, port):
    """Probe loopback directly, even with a system HTTP proxy configured."""
    conn = HTTPConnection(host, port, timeout=0.75)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        if response.status != 200:
            return False
        body = json.loads(response.read(1024))
        return isinstance(body, dict) and body.get("app") == "HiveMind Studio"
    except (OSError, ValueError, HTTPException):
        return False
    finally:
        conn.close()


def main():
    """Start or reopen the local server."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    host = "127.0.0.1"
    for port in range(args.port, args.port + 12):
        try:
            server = LocalServer((host, port), Handler)
            break
        except OSError:
            if already_running(host, port):
                url = f"http://{host}:{port}/"
                if args.open:
                    webbrowser.open(url)
                print(f"HiveMind đang chạy tại {url}")
                return
    else:
        sys.exit("Không tìm thấy cổng trống.")
    url = f"http://{host}:{server.server_port}/"
    print(f"HiveMind  {url}   (Ctrl+C để dừng)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
