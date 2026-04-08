#!/usr/bin/env python3
"""
Campus Map — static files + API reverse proxy on a single port (8000).

Why: The browser loads the map from http://localhost:8000 but the classify
and NLP backends listen on 5002 and 5001. If you only SSH-forward port 8000,
fetch('http://localhost:5002/...') hits your laptop (nothing listening) and
the UI shows "API offline".  This server proxies:

  POST /api/classify  →  http://127.0.0.1:5002/classify
  POST /api/parse     →  http://127.0.0.1:5001/parse

Run with the same Python that has Flask (project venv recommended):

  cd campus_map_app && ../../.venv/bin/python run.py

Or: pip install flask && python3 run.py
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
import webbrowser
from threading import Timer

from flask import Flask, Response, abort, request, send_from_directory

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

PORT = int(os.environ.get("PORT", "8000"))
CLASSIFY_UPSTREAM = os.environ.get("CLASSIFY_UPSTREAM", "http://127.0.0.1:5002/classify")
NLP_UPSTREAM = os.environ.get("NLP_UPSTREAM", "http://127.0.0.1:5001/parse")
VOICE_UPSTREAM   = os.environ.get("VOICE_UPSTREAM",   "http://127.0.0.1:5001/voice")
COURSES_UPSTREAM = os.environ.get("COURSES_UPSTREAM", "http://127.0.0.1:5001/courses")

app = Flask(__name__)


def _proxy_request(url: str, method: str, body: bytes | None, headers: dict) -> Response:
    req = urllib.request.Request(url, data=body, method=method)
    for k, v in headers.items():
        if v:
            req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return Response(
                resp.read(),
                status=resp.status,
                content_type=resp.headers.get("Content-Type", "application/json"),
            )
    except urllib.error.HTTPError as e:
        return Response(
            e.read(),
            status=e.code,
            content_type=e.headers.get("Content-Type", "application/json"),
        )
    except urllib.error.URLError:
        return Response(
            b'{"error":"upstream unreachable - is the backend running on the server?"}',
            status=502,
            content_type="application/json",
        )


@app.route("/api/classify", methods=["POST"])
def proxy_classify():
    ct = request.headers.get("Content-Type", "")
    return _proxy_request(
        CLASSIFY_UPSTREAM,
        "POST",
        request.get_data(),
        {"Content-Type": ct} if ct else {},
    )


@app.route("/api/parse", methods=["POST"])
def proxy_parse():
    return _proxy_request(
        NLP_UPSTREAM,
        "POST",
        request.get_data(),
        {"Content-Type": "application/json"},
    )


@app.route("/api/voice", methods=["POST"])
def proxy_voice():
    ct = request.headers.get("Content-Type", "")
    return _proxy_request(
        VOICE_UPSTREAM,
        "POST",
        request.get_data(),
        {"Content-Type": ct} if ct else {},
    )


@app.route("/api/courses", methods=["POST"])
def proxy_courses():
    return _proxy_request(
        COURSES_UPSTREAM,
        "POST",
        request.get_data(),
        {"Content-Type": "application/json"},
    )


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/<path:path>")
def static_files(path):
    if path.startswith("api/"):
        abort(404)
    fp = os.path.join(ROOT, path)
    if not os.path.isfile(fp):
        abort(404)
    return send_from_directory(ROOT, path)


if __name__ == "__main__":
    url = f"http://localhost:{PORT}"
    print("=" * 50)
    print("  Carleton Campus Map + API proxy")
    print("=" * 50)
    print(f"\n  Map + proxied APIs:  {url}")
    print(f"  (forwards classify → {CLASSIFY_UPSTREAM})")
    print(f"  (forwards NLP      → {NLP_UPSTREAM})")
    print(f"  (forwards voice    → {VOICE_UPSTREAM})")
    print("\n  Forward only port 8000 over SSH:")
    print(f"    ssh -L 8000:localhost:8000 user@server")
    print("\n" + "=" * 50 + "\n")
    Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
