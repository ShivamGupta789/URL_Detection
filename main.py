"""
Flask web app for the phishing URL detector.

    python main.py                         # http://127.0.0.1:8000
    gunicorn -w 2 -b 0.0.0.0:8000 "main:create_app()"

Pages:  /  (checker)   /insights  (model accuracy charts)   /learn  (URL parts + DNS demo)
API:    POST /predict {"url"}   POST /api/anatomy {"url"}   GET /health
        POST /api/dns {"url"}  -> final IPs (OS resolver) + a real hop-by-hop trace (dns_trace.py)

Environment variables: MODEL_DIR (default ./artifacts), HOST, PORT, FLASK_DEBUG=1.
"""
import logging
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

import dns_trace
from detector import InvalidURL, PhishingDetector

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
REPORT_IMAGES = {"roc_curves.png", "confusion_matrices.png", "lightgbm_feature_importance.png"}
DNS_TIMEOUT = 3.0
TRACE_TIMEOUT = 8.0      # the whole root -> TLD -> nameserver walk
_dns_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dns")


def resolve(host: str) -> dict:
    """Real DNS lookup through the operating system's resolver."""
    start = time.perf_counter()
    try:
        infos = _dns_pool.submit(socket.getaddrinfo, host, None, 0, socket.SOCK_STREAM, 0,
                                 socket.AI_CANONNAME).result(timeout=DNS_TIMEOUT)
    except FutureTimeout:
        return {"found": False, "error": "The DNS lookup timed out."}
    except (socket.gaierror, UnicodeError, OSError):
        return {"found": False, "error": "No DNS record: this domain doesn't exist (or can't be reached)."}
    ms = round((time.perf_counter() - start) * 1000, 1)
    v4 = sorted({i[4][0] for i in infos if i[0] == socket.AF_INET})
    v6 = sorted({i[4][0] for i in infos if i[0] == socket.AF_INET6})
    canon = next((i[3] for i in infos if i[3]), "")
    return {"found": True, "ipv4": v4[:8], "ipv6": v6[:8], "ms": ms,
            "canonical": canon if canon and canon.rstrip(".") != host else ""}


def trace(host: str) -> dict:
    """Hop-by-hop lookup (root -> TLD -> the domain's nameservers), see dns_trace.py."""
    try:
        return _dns_pool.submit(dns_trace.trace, host).result(timeout=TRACE_TIMEOUT)
    except FutureTimeout:
        return {"ok": False, "hops": [], "error": "The step-by-step lookup timed out."}


def create_app(detector: PhishingDetector | None = None) -> Flask:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024       # requests only carry one URL
    app.json.sort_keys = False
    # Load the models once at startup, so the first request isn't slow and a
    # missing/broken model file stops the app immediately with a clear error.
    detector = detector or PhishingDetector(os.getenv("MODEL_DIR", BASE_DIR / "artifacts"))
    app.extensions["detector"] = detector

    def url_from_json():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or "url" not in data:
            abort(400, description='Send JSON like {"url": "example.com"}.')
        return data["url"]

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return render_template("index.html", page="check", info=detector.info())

    @app.get("/insights")
    def insights():
        return render_template("insights.html", page="insights", info=detector.info(),
                               report=detector.report())

    @app.get("/learn")
    def learn():
        return render_template("learn.html", page="learn", info=detector.info())

    @app.get("/reports/<name>")
    def report_image(name):
        if name not in REPORT_IMAGES:
            abort(404)
        return send_from_directory(REPORT_DIR, name, max_age=3600)

    # -------------------------------------------------------------------- API
    @app.post("/predict")
    def predict():
        return jsonify(detector.predict(url_from_json()))

    @app.post("/api/anatomy")
    def anatomy():
        url = detector.clean(url_from_json())
        return jsonify(parts=detector.anatomy(url), domain=detector.uf.registered_domain(url))

    @app.post("/api/dns")
    def dns():
        host = detector.dns_host(url_from_json())
        if not host:
            return jsonify(host="", found=False, error="This link uses an IP address, so no DNS lookup is needed.")
        return jsonify(host=host, **resolve(host), trace=trace(host))

    @app.get("/health")
    def health():
        return jsonify(status="ok", **detector.info())

    # ----------------------------------------------------------------- errors
    @app.errorhandler(InvalidURL)
    def invalid_url(e):
        return jsonify(error=str(e)), 400

    @app.errorhandler(413)
    def too_large(e):
        return jsonify(error="The request is too large. Send a single URL."), 413

    @app.errorhandler(HTTPException)
    def http_error(e):
        return jsonify(error=e.description), e.code

    @app.errorhandler(Exception)
    def server_error(e):
        app.logger.exception("unhandled error on %s", request.path)
        return jsonify(error="Something went wrong. Please try again."), 500

    return app


if __name__ == "__main__":
    create_app().run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")),
                     debug=os.getenv("FLASK_DEBUG") == "1")
