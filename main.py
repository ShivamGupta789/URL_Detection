"""
Flask web app for the phishing URL detector.

    python main.py                         # http://127.0.0.1:8000
    gunicorn -w 2 -b 0.0.0.0:8000 main:app         # also the entry point on Vercel

Pages:  /  (checker)   /insights  (model accuracy charts)   /dashboard  (evaluation + live timings)
        /learn  (URL parts + DNS demo)
API:    POST /api/analyze {"url"}  -> every stage: models (status, time), aggregation, reasons, parts
        POST /predict {"url"}  (original endpoint, kept)   POST /api/anatomy {"url"}   GET /health
        POST /api/dns {"url"}  -> final IPs (OS resolver) + a real hop-by-hop trace (dns_trace.py)
        GET /api/metrics  -> this server's measured timings   GET /api/evaluation -> reports/evaluation.json

Environment variables: MODEL_DIR (default ./artifacts), HOST, PORT, FLASK_DEBUG=1.
"""
import json
import logging
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

from flask import Flask, abort, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

import dns_trace
from detector import InvalidURL, ModelsUnavailable, PhishingDetector
from phishguard.limits import RateLimiter, TTLCache
from phishguard.telemetry import Telemetry

BASE_DIR = Path(__file__).resolve().parent
# Static files live in public/static: Vercel serves public/ from its CDN, and Flask serves the
# same folder at /static when running locally, with gunicorn or in Docker.
STATIC_DIR = BASE_DIR / "public" / "static"
# Inline scripts are not allowed: page data is passed as <script type="application/json">.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'self'")
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",          # a checked link can be in the page address
    "X-Frame-Options": "SAMEORIGIN",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
REPORT_DIR = BASE_DIR / "reports"
EVALUATION_FILE = REPORT_DIR / "evaluation.json"   # written by training/evaluate_ensembles.py --publish
DNS_TIMEOUT = 3.0
TRACE_TIMEOUT = 8.0      # the whole root -> TLD -> nameserver walk
DNS_CACHE_SECONDS = 300  # repeat lookups of the same host within 5 minutes reuse the result
DNS_RATE_LIMIT = 20      # new (uncached) DNS lookups per client per minute
API_SCHEMA_VERSION = 1
log = logging.getLogger("phishguard")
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
    app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024       # requests only carry one URL
    app.json.sort_keys = False
    # Load the models once at startup (never per request). A model that fails to load is
    # reported as unavailable; if none of the ensemble models load, the app doesn't start.
    detector = detector or PhishingDetector(os.getenv("MODEL_DIR", BASE_DIR / "artifacts"))
    app.extensions["detector"] = detector
    dns_cache = TTLCache(ttl=DNS_CACHE_SECONDS)
    dns_limit = RateLimiter(limit=DNS_RATE_LIMIT, window=60)
    telemetry = Telemetry()
    app.extensions["telemetry"] = telemetry
    try:
        evaluation = json.loads(EVALUATION_FILE.read_text())
    except (OSError, ValueError):
        log.warning("no evaluation summary at %s: /dashboard shows live timings only", EVALUATION_FILE)
        evaluation = None

    def url_from_json():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or "url" not in data:
            abort(400, description='Send JSON like {"url": "example.com"}.')
        return data["url"]

    def error(message, code, status):
        return jsonify(error=message, code=code), status

    def wants_page():
        """A browser asking for a page gets an HTML error page; API clients keep getting JSON."""
        api = request.path.startswith(("/api/", "/predict", "/health"))
        return not api and request.accept_mimetypes.best_match(["application/json", "text/html"]) == "text/html"

    def error_page(title, message, status):
        return render_template("error.html", page=None, info=detector.info(), title=title, message=message,
                               status=status), status

    @app.context_processor
    def site_url():
        # The public address of this site, for link previews (Open Graph needs absolute URLs).
        # Behind Vercel's proxy Flask sees http; the forwarded header says what the visitor used.
        scheme = request.headers.get("X-Forwarded-Proto", request.scheme).split(",")[0].strip()
        return {"site_url": f"{scheme if scheme in ('http', 'https') else 'https'}://{request.host}"}

    @app.before_request
    def start_timer():
        g.start = time.perf_counter()

    @app.after_request
    def log_request(response):
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        if request.path.startswith(("/api/", "/predict")):
            # Only the registered domain is logged, never the full link: links can carry
            # personal data (tokens, e-mail addresses) in their path or query.
            log.info("%s %s %s %.1fms%s", request.method, request.path, response.status_code,
                     (time.perf_counter() - g.get("start", time.perf_counter())) * 1000,
                     f" domain={g.domain} verdict={g.verdict}" if "verdict" in g else "")
        return response

    def analyse(url):
        start = time.perf_counter()
        result = detector.predict(url)
        telemetry.record("prediction", (time.perf_counter() - start) * 1000)
        for m in result["models"]:
            if m["status"] == "ok":
                telemetry.record(f"model:{m['name']}", m["ms"])
        telemetry.count(request.path, result["verdict"])
        g.domain, g.verdict = result["domain"], result["verdict"]
        return result

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return render_template("index.html", page="check", info=detector.info())

    @app.get("/insights")
    def insights():
        return render_template("insights.html", page="insights", info=detector.info(),
                               report=detector.report(), sanity=detector.sanity_check(),
                               importance=detector.feature_importance())

    @app.get("/learn")
    def learn():
        return render_template("learn.html", page="learn", info=detector.info())

    @app.get("/dashboard")
    def dashboard():
        return render_template("dashboard.html", page="dashboard", info=detector.info(), evaluation=evaluation)

    # -------------------------------------------------------------------- API
    @app.post("/predict")
    def predict():
        """Original endpoint, kept for compatibility (same fields; new ones are only added)."""
        return jsonify(analyse(url_from_json()))

    @app.post("/api/analyze")
    def analyze():
        """Every stage of the analysis in one response (see README.md for the format)."""
        start = time.perf_counter()
        result = analyse(url_from_json())
        predicted = time.perf_counter()
        explanations = detector.explain(result["checked"])
        done = time.perf_counter()
        telemetry.record("explanations", (done - predicted) * 1000)
        telemetry.record("analyze_total", (done - start) * 1000)
        return jsonify(schema_version=API_SCHEMA_VERSION, **result, explanations=explanations,
                       timing={"total_ms": round((done - start) * 1000, 2),
                               "prediction_ms": round((predicted - start) * 1000, 2),
                               "models_ms": round(sum(m["ms"] or 0 for m in result["models"]), 2),
                               "explanations_ms": round((done - predicted) * 1000, 2)})

    @app.post("/api/anatomy")
    def anatomy():
        url = detector.clean(url_from_json())
        return jsonify(parts=detector.anatomy(url), domain=detector.uf.registered_domain(url))

    @app.post("/api/dns")
    def dns():
        host = detector.dns_host(url_from_json())
        if not host:
            return jsonify(host="", found=False, error="This link uses an IP address, so no DNS lookup is needed.")
        cached = dns_cache.get(host)
        if cached:
            value, age = cached
            return jsonify(host=host, **value, cached=True, cached_age_s=round(age))
        allowed, retry = dns_limit.allow(request.remote_addr or "?")
        if not allowed:
            resp = error(f"Too many DNS lookups. Please wait {retry:.0f} seconds.", "rate_limited", 429)
            resp[0].headers["Retry-After"] = str(max(1, int(retry)))
            return resp
        t0 = time.perf_counter()
        value = {**resolve(host)}
        t1 = time.perf_counter()
        value["trace"] = trace(host)
        telemetry.record("dns_resolve", (t1 - t0) * 1000)
        telemetry.record("dns_trace", (time.perf_counter() - t1) * 1000)
        telemetry.count(request.path)
        dns_cache.put(host, value)
        return jsonify(host=host, **value, cached=False, cached_age_s=0)

    @app.get("/api/metrics")
    def metrics():
        """Timings measured on this server since it started (numbers only, no links)."""
        return jsonify(**telemetry.summary(), model_status=detector.registry.status())

    @app.get("/api/evaluation")
    def evaluation_summary():
        if evaluation is None:
            return error("No evaluation summary on this server.", "not_found", 404)
        return jsonify(evaluation)

    @app.get("/health")
    def health():
        info = detector.info()
        degraded = any(m["voting"] and not m["loaded"] for m in info["model_status"])
        return jsonify(status="degraded" if degraded else "ok", **info)

    # ----------------------------------------------------------------- errors
    # Every error is JSON {"error": <message safe to show>, "code": <machine-readable>}.
    # Internal details (paths, stack traces) only go to the server log.
    @app.errorhandler(InvalidURL)
    def invalid_url(e):
        return error(str(e), "invalid_url", 400)

    @app.errorhandler(ModelsUnavailable)
    def models_unavailable(e):
        log.error("too few models available: %s", e)
        return error(str(e), "models_unavailable", 503)

    @app.errorhandler(413)
    def too_large(e):
        return error("The request is too large. Send a single URL.", "too_large", 413)

    @app.errorhandler(HTTPException)
    def http_error(e):
        if e.code == 404 and wants_page():
            return error_page("Page not found", "There's no page at this address. It may have moved, or the "
                              "address may have a typo.", 404)
        codes = {400: "bad_request", 404: "not_found", 405: "method_not_allowed"}
        return error(e.description, codes.get(e.code, "http_error"), e.code)

    @app.errorhandler(Exception)
    def server_error(e):
        log.exception("unhandled error on %s", request.path)
        if wants_page():
            return error_page("Something went wrong", "The server ran into a problem showing this page. "
                              "Please try again in a moment.", 500)
        return error("Something went wrong. Please try again.", "server_error", 500)

    return app


# The WSGI entry point: gunicorn ("main:app") and Vercel look for a module-level `app`.
# The models are loaded once, here, when the module is first imported.
app = create_app()

if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")),
            debug=os.getenv("FLASK_DEBUG") == "1")
