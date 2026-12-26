"""
Draw where the robot may drive, on a map of the court, from a phone or laptop.

    python -m rebounder.area                 # edits area.yaml
    python -m rebounder.area --file gym.yaml --port 8090

Open the address it prints. Drag the corners of the boundary, put posts and
benches where they stand, press Save. Give the file to the tracker:

    python -m rebounder.app track ... --area area.yaml

The page only edits this file. A robot that is already running keeps its old
boundary until it is started again. The key in the address keeps strangers on
the same network out; it is new every time.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import math
import os
import secrets
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

from .config import load_config
from .nav import Area, Scene

PAGE = Path(__file__).with_name("area.html")
LIMIT = 60.0                         # metres from the hoop; beyond this it is a typing error


def _numbers(row, sizes, what):
    if not isinstance(row, (list, tuple)) or len(row) not in sizes or not all(
            isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q) for q in row):
        raise ValueError(f"{what}: expected {' or '.join(map(str, sizes))} numbers, got {row!r}")
    if any(abs(q) > LIMIT for q in row):
        raise ValueError(f"{what}: more than {LIMIT:.0f} m from the hoop")
    return [round(float(q), 2) for q in row]


def check(boundary, fixed) -> dict:
    """Cleaned-up values, or ValueError saying what is wrong in words for the user."""
    if not isinstance(boundary, (list, tuple)) or not 3 <= len(boundary) <= 40:
        raise ValueError("The boundary needs 3 to 40 corners.")
    if not isinstance(fixed, (list, tuple)) or len(fixed) > 40:
        raise ValueError("At most 40 obstacles.")
    boundary = [_numbers(p, (2,), f"corner {i + 1}") for i, p in enumerate(boundary)]
    fixed = [_numbers(f, (3, 5), f"obstacle {i + 1}") for i, f in enumerate(fixed)]
    if any(not 0 < f[-1] <= 5 for f in fixed):
        raise ValueError("An obstacle's radius must be between 0 and 5 m.")
    area, n = Area(boundary), len(boundary)
    sides = Scene(area, area.lines(0.0))
    gaps = sides.gaps(area.a, area.b)
    if any(gaps[i, j] < 1e-6 for i in range(n) for j in range(i) if i - j not in (1, n - 1)):
        raise ValueError("The boundary crosses itself.")
    x, y = area.a.T
    size = abs(float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))) / 2
    if size < 4:
        raise ValueError("The area is smaller than 4 m².")
    return {"boundary": boundary, "fixed": fixed}


def read(path: str) -> dict:
    nav = load_config(path if os.path.exists(path) else None).nav
    return {"boundary": [list(p) for p in nav.boundary], "fixed": [list(f) for f in nav.fixed]}


def write(path: str, data: dict) -> dict:
    """Other settings in the file are kept."""
    if not isinstance(data, dict):
        raise ValueError("Expected a boundary and obstacles.")
    clean = check(data.get("boundary"), data.get("fixed", []))
    old = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = yaml.safe_load(f) or {}
    old["nav"] = {**(old.get("nav") or {}), **clean}
    with open(path + ".new", "w", encoding="utf-8") as f:
        yaml.safe_dump(old, f, default_flow_style=None, sort_keys=False)
    os.replace(path + ".new", path)      # never leave half a file behind
    return clean


def make_server(path: str, port: int, key: str) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _handle(self, post: bool) -> None:
            url = urlparse(self.path)
            given = parse_qs(url.query).get("key", [""])[0]
            if not hmac.compare_digest(given.encode(), key.encode()):
                return self._send(403, b'{"error": "Open the full address, including the key."}')
            try:
                if url.path == "/" and not post:
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path != "/area":
                    return self._send(404, b'{"error": "not found"}')
                if not post:
                    return self._send(200, json.dumps(read(path)).encode())
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length < 100_000:
                    raise ValueError("Nothing to save.")
                self._send(200, json.dumps(write(path, json.loads(self.rfile.read(length)))).encode())
            except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as e:
                self._send(400, json.dumps({"error": str(e)}).encode())

        def do_GET(self):
            self._handle(False)

        def do_POST(self):
            self._handle(True)

    return ThreadingHTTPServer(("0.0.0.0", port), Handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default="area.yaml")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args(argv)
    key = secrets.token_urlsafe(6)
    server = make_server(a.file, a.port, key)
    print(f"Open http://{socket.gethostname()}.local:{a.port}/?key={key} on a phone on the same network,\n"
          f"or   http://localhost:{a.port}/?key={key} on this machine. Ctrl+C stops it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
