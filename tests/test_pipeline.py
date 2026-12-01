"""
Phase 2 behaviour: isolated models, aggregation, /api/analyze, error codes, DNS cache and
rate limit. Uses the real models; failures are simulated by patching one model at a time.
"""
import logging
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main  # noqa: E402
from detector import ModelsUnavailable, PhishingDetector  # noqa: E402
from phishguard.aggregate import soft_vote  # noqa: E402
from phishguard.limits import RateLimiter, TTLCache  # noqa: E402

VOTING = ["logreg_char", "lightgbm", "char_cnn"]


@pytest.fixture(scope="module")
def detector():
    return PhishingDetector(ROOT / "artifacts")


@pytest.fixture
def client(detector):
    app = main.create_app(detector)
    app.config["TESTING"] = True
    return app.test_client()


def break_model(monkeypatch, detector, *names):
    real = detector.registry._predict

    def fake(name, urls):
        if name in names:
            raise RuntimeError("simulated failure")
        return real(name, urls)
    monkeypatch.setattr(detector.registry, "_predict", fake)


# ------------------------------------------------------------- each model
@pytest.mark.parametrize("url", ["google.com", "paypal-secure-login.verify-account.xyz/signin"])
def test_every_model_reports_status_time_and_probability(detector, url):
    r = detector.predict(url)
    assert [m["name"] for m in r["models"]] == VOTING
    for m in r["models"]:
        assert m["status"] == "ok" and m["voting"] is True
        assert 0 <= m["probability"] <= 1 and m["ms"] >= 0


def test_each_model_alone_matches_batch_scoring(detector):
    url = "appleid.apple.com.verify-session.top/login"
    batch = detector.model_scores([url])
    for m in detector.registry.run(url):
        assert m["probability"] == pytest.approx(float(batch[m["name"]][0]))


def test_score_is_the_plain_average_of_the_voting_models(detector):
    r = detector.predict("amaz0n-security-alert.com/verify?id=8823")
    probs = [m["probability"] for m in r["models"] if m["voting"]]
    assert r["model_probability"] == pytest.approx(sum(probs) / 3, abs=1e-4)
    agg = r["aggregation"]
    assert agg["method"] == "soft_vote" and agg["models_used"] == VOTING and not agg["degraded"]
    assert agg["score"] == r["model_probability"] and agg["threshold"] == 0.36


def test_agreement_counts_models_at_their_own_cutoff(detector):
    r = detector.predict("paypal-secure-login.verify-account.xyz/signin")
    a = r["aggregation"]["agreement"]
    assert a["phishing"] == sum(m["probability"] >= 0.5 for m in r["models"]) and a["total"] == 3


# ---------------------------------------------------------- failures
def test_one_model_failing_gives_a_degraded_result(monkeypatch, detector):
    break_model(monkeypatch, detector, "char_cnn")
    r = detector.predict("paypal-secure-login.verify-account.xyz/signin")
    cnn = next(m for m in r["models"] if m["name"] == "char_cnn")
    assert cnn["status"] == "error" and cnn["probability"] is None and "simulated" not in cnn["error"]
    others = [m["probability"] for m in r["models"] if m["status"] == "ok"]
    assert r["model_probability"] == pytest.approx(sum(others) / 2, abs=1e-4)
    assert r["aggregation"]["degraded"] and r["aggregation"]["models_failed"] == ["char_cnn"]
    assert r["verdict"] == "phishing"


def test_too_many_failures_give_no_verdict(monkeypatch, detector, client):
    break_model(monkeypatch, detector, "char_cnn", "lightgbm")
    with pytest.raises(ModelsUnavailable):
        detector.predict("google.com")
    for path in ("/predict", "/api/analyze"):
        r = client.post(path, json={"url": "google.com"})
        assert r.status_code == 503 and r.get_json()["code"] == "models_unavailable"
        assert "simulated" not in r.get_json()["error"]


def test_out_of_range_probability_counts_as_failure(monkeypatch, detector):
    real = detector.registry._predict
    monkeypatch.setattr(detector.registry, "_predict",
                        lambda name, urls: [float("nan")] if name == "lightgbm" else real(name, urls))
    r = detector.predict("google.com")
    assert next(m for m in r["models"] if m["name"] == "lightgbm")["status"] == "error"


@pytest.fixture
def model_copy(tmp_path):
    d = tmp_path / "artifacts"
    shutil.copytree(ROOT / "artifacts", d, ignore=shutil.ignore_patterns("__pycache__"))
    return d


def test_broken_model_file_is_isolated_at_startup(model_copy):
    (model_copy / "lightgbm.joblib").write_bytes(b"not a model")
    det = PhishingDetector(model_copy)
    r = det.predict("paypal-secure-login.verify-account.xyz/signin")
    lgb = next(m for m in r["models"] if m["name"] == "lightgbm")
    assert lgb["status"] == "unavailable" and r["aggregation"]["degraded"]
    app = main.create_app(det)
    health = app.test_client().get("/health").get_json()
    assert health["status"] == "degraded"
    assert str(model_copy) not in str(health)            # no server paths in responses


def test_no_working_models_stops_startup(model_copy):
    for f in ("logreg_char.joblib", "lightgbm.joblib", "char_cnn.onnx"):
        (model_copy / f).write_bytes(b"broken")
    with pytest.raises(RuntimeError):
        PhishingDetector(model_copy)


def test_extra_model_is_shown_but_does_not_vote(model_copy, detector):
    # Stand-in for a recovered random_forest.joblib (same interface as the LightGBM pipeline).
    shutil.copy(model_copy / "lightgbm.joblib", model_copy / "random_forest.joblib")
    det = PhishingDetector(model_copy)
    url = "appleid.apple.com.verify-session.top/login"
    r = det.predict(url)
    rf = next(m for m in r["models"] if m["name"] == "random_forest")
    assert rf["voting"] is False and rf["status"] == "ok"
    assert r["aggregation"]["models_used"] == VOTING
    assert r["probability"] == detector.predict(url)["probability"]


# ---------------------------------------------------------- /api/analyze
def test_analyze_endpoint(client):
    r = client.post("/api/analyze", json={"url": "https://g00gle.com/login"})
    assert r.status_code == 200
    d = r.get_json()
    assert d["schema_version"] == 1 and d["verdict"] == "phishing"
    for key in ("checked", "domain", "models", "aggregation", "reasons", "parts", "timing"):
        assert key in d
    assert d["timing"]["total_ms"] >= d["timing"]["models_ms"] > 0


def test_predict_keeps_its_original_fields(client):
    d = client.post("/predict", json={"url": "google.com"}).get_json()
    for key in ("url", "checked", "normalized", "domain", "verdict", "is_phishing", "flagged_by_rule",
                "probability", "model_probability", "threshold", "allowlisted", "models", "reasons", "parts"):
        assert key in d
    assert {"name", "label", "probability"} <= set(d["models"][0])


@pytest.mark.parametrize("path,body,status,code", [
    ("/api/analyze", {"url": ""}, 400, "invalid_url"),
    ("/api/analyze", {"nope": 1}, 400, "bad_request"),
    ("/api/analyze", None, 400, "bad_request"),
    ("/api/nothing", {"url": "a.com"}, 404, "not_found"),
])
def test_errors_have_a_code(client, path, body, status, code):
    r = client.post(path, json=body) if body is not None else client.post(path, data="x")
    assert r.status_code == status and r.get_json()["code"] == code and r.get_json()["error"]


def test_get_on_analyze_not_allowed(client):
    r = client.get("/api/analyze")
    assert r.status_code == 405 and r.get_json()["code"] == "method_not_allowed"


def test_log_has_domain_but_not_the_full_link(client, caplog):
    with caplog.at_level(logging.INFO, logger="phishguard"):
        client.post("/api/analyze", json={"url": "https://evil-login.xyz/reset?token=SECRET123&email=a@b.com"})
    text = caplog.text
    assert "evil-login.xyz" in text and "SECRET123" not in text and "a@b.com" not in text


# ---------------------------------------------------------------- DNS
FAKE = {"found": True, "ipv4": ["192.0.2.1"], "ipv6": [], "ms": 1.0, "canonical": ""}


def test_dns_results_are_cached(monkeypatch, client):
    calls = []
    monkeypatch.setattr(main, "resolve", lambda h: calls.append(h) or FAKE)
    monkeypatch.setattr(main, "trace", lambda h: {"ok": False, "hops": [], "error": "x"})
    a = client.post("/api/dns", json={"url": "cache-test.com"}).get_json()
    b = client.post("/api/dns", json={"url": "https://cache-test.com/other"}).get_json()
    assert calls == ["cache-test.com"]
    assert a["cached"] is False and b["cached"] is True and b["ipv4"] == ["192.0.2.1"]


def test_dns_rate_limit(monkeypatch, detector):
    monkeypatch.setattr(main, "DNS_RATE_LIMIT", 2)
    monkeypatch.setattr(main, "resolve", lambda h: FAKE)
    monkeypatch.setattr(main, "trace", lambda h: {"ok": False, "hops": [], "error": "x"})
    c = main.create_app(detector).test_client()
    codes = [c.post("/api/dns", json={"url": f"rl{i}.com"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]
    r = c.post("/api/dns", json={"url": "rl0.com"})          # cached answers aren't limited
    assert r.status_code == 200
    r = c.post("/api/dns", json={"url": "rl9.com"})
    assert r.get_json()["code"] == "rate_limited" and int(r.headers["Retry-After"]) >= 1


# ------------------------------------------------------------ helpers
def test_ttl_cache_expires_and_evicts():
    now = [0.0]
    c = TTLCache(ttl=10, max_items=2, clock=lambda: now[0])
    c.put("a", 1)
    now[0] = 5
    assert c.get("a") == (1, 5)
    now[0] = 11
    assert c.get("a") is None
    c.put("x", 1), c.put("y", 2), c.put("z", 3)
    assert c.get("x") is None and c.get("z")[0] == 3


def test_rate_limiter_window():
    now = [0.0]
    rl = RateLimiter(limit=2, window=60, clock=lambda: now[0])
    assert rl.allow("ip")[0] and rl.allow("ip")[0]
    ok, retry = rl.allow("ip")
    assert not ok and retry == 60
    assert rl.allow("other")[0]
    now[0] = 60
    assert rl.allow("ip")[0]


def test_soft_vote_needs_two_models():
    one = [{"name": "a", "status": "ok", "probability": 0.9}, {"name": "b", "status": "error", "probability": None}]
    with pytest.raises(ModelsUnavailable):
        soft_vote(one, ["a", "b"], 0.36)


def test_telemetry_percentiles_and_window():
    from phishguard.telemetry import Telemetry
    t = Telemetry(window=100, clock=lambda: 1000.0)
    for v in range(1, 201):                     # only the last 100 (101..200) are kept
        t.record("x", v)
    t.record("x", None)
    s = t.summary()["stages"]["x"]
    assert s["n"] == 100 and s["max"] == 200 and s["p50"] == 150 and s["p95"] == 195
    t.count("/api/analyze", "safe"); t.count("/api/dns")
    assert t.summary()["requests"] == {"/api/analyze": 1, "/api/dns": 1} and t.summary()["verdicts"] == {"safe": 1}


# ------------------------------------------------------------- OpenMP runtime (Vercel)
def test_vendored_libgomp_is_the_linux_openmp_runtime():
    from phishguard.models import VENDORED_LIBGOMP
    data = VENDORED_LIBGOMP.read_bytes()
    assert data[:4] == b"\x7fELF" and data[4] == 2          # 64-bit ELF
    assert b"libgomp.so.1\x00" in data and b"GOMP_4.5\x00" in data


def test_ensure_openmp_prefers_the_system_copy_and_falls_back_to_vendored(monkeypatch):
    from phishguard import models
    loaded = []

    def fake_cdll(name, mode=None):
        loaded.append(name)
        if name == "libgomp.so.1" and system_has_it:
            return object()
        if name == "libgomp.so.1":
            raise OSError("not found")
        return object()

    monkeypatch.setattr(models.ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(models.sys, "platform", "linux")
    monkeypatch.setattr(models.platform, "machine", lambda: "x86_64")
    system_has_it = True
    assert models.ensure_openmp() == "system" and loaded == ["libgomp.so.1"]
    loaded.clear()
    system_has_it = False
    assert models.ensure_openmp() == "vendored" and loaded == ["libgomp.so.1", str(models.VENDORED_LIBGOMP)]
    monkeypatch.setattr(models.sys, "platform", "darwin")
    assert models.ensure_openmp() == "not-needed"
