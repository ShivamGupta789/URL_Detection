"""
Explanations must be the models' own numbers: the exact methods have to add up to the
model's raw score, and every explanation must reproduce the probability the model gave.
"""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main  # noqa: E402
from detector import PhishingDetector  # noqa: E402

URLS = [
    "paypal-secure-login.verify-account.xyz/signin",
    "https://github.com/login",
    "g00gle.com",
    "http://192.168.13.7/bank/update.php",
    "https://en.wikipedia.org/wiki/Phishing",
    "xn--pple-43d.com/login",
    "https://example.com/" + "a/" * 150,                     # longer than the CNN's 200 characters
    "https://www.bbc.co.uk/news?ü=1",                        # percent-encoded non-ASCII
]
logit = lambda p: math.log(p / (1 - p))


@pytest.fixture(scope="module")
def detector():
    return PhishingDetector(ROOT / "artifacts")


@pytest.fixture(scope="module")
def cases(detector):
    out = {}
    for u in URLS:
        clean = detector.clean(u)
        out[u] = (detector.explain(clean), {m["name"]: m["probability"] for m in detector.registry.run(clean)})
    return out


@pytest.mark.parametrize("url", URLS)
def test_logreg_contributions_add_up_to_the_model_logit(cases, url):
    e, probs = cases[url]
    lr = e["logreg_char"]
    assert lr["status"] == "ok" and lr["method"] == "exact"
    assert lr["probability"] == pytest.approx(probs["logreg_char"], abs=1e-4)
    # each per-character value is rounded to 4 decimals, so allow that rounding per character
    tol = 1e-3 + 5e-5 * len(lr["chars"])
    assert lr["intercept"] + sum(lr["chars"]) == pytest.approx(lr["logit"], abs=tol)
    assert len(lr["chars"]) == len(lr["input"])
    p = min(max(probs["logreg_char"], 1e-12), 1 - 1e-12)
    assert lr["logit"] == pytest.approx(logit(p), abs=1e-3) or abs(lr["logit"]) > 20


@pytest.mark.parametrize("url", URLS)
def test_logreg_ngrams_come_from_the_link(cases, url):
    lr = cases[url][0]["logreg_char"]
    for r in lr["top_phishing"] + lr["top_legit"]:
        assert r["ngram"] in lr["input"] and 3 <= len(r["ngram"]) <= 5
    assert all(r["contribution"] > 0 for r in lr["top_phishing"])
    assert all(r["contribution"] < 0 for r in lr["top_legit"])


@pytest.mark.parametrize("url", URLS)
def test_lightgbm_contributions_add_up_to_the_raw_score(cases, url):
    e, probs = cases[url]
    lg = e["lightgbm"]
    assert lg["status"] == "ok" and lg["n_features"] == 41 and len(lg["features"]) == 41
    assert lg["probability"] == pytest.approx(probs["lightgbm"], abs=1e-4)
    assert lg["base"] + sum(f["contribution"] for f in lg["features"]) == pytest.approx(lg["logit"], abs=2e-3)
    contribs = [abs(f["contribution"]) for f in lg["features"]]
    assert contribs == sorted(contribs, reverse=True)


def test_lightgbm_feature_values_are_the_real_features(detector):
    url = "paypal-secure-login.verify-account.xyz/signin"
    lg = detector.explain(url)["lightgbm"]
    real = detector.uf.url_feature_dict(detector.clean(url))
    for f in lg["features"]:
        assert f["value"] == pytest.approx(real[f["name"]], abs=1e-3)


@pytest.mark.parametrize("url", URLS)
def test_cnn_occlusion_is_measured_on_the_real_input(cases, detector, url):
    e, probs = cases[url]
    cnn = e["char_cnn"]
    assert cnn["status"] == "ok" and cnn["method"] == "occlusion"
    assert cnn["probability"] == pytest.approx(probs["char_cnn"], abs=1e-4)
    norm = detector.uf.normalize_url(detector.clean(url))
    assert cnn["input"] == norm[:200] and cnn["length"] == len(cnn["chars"]) == min(len(norm), 200)
    assert cnn["truncated"] == (len(norm) > 200)
    for t in cnn["top"]:
        assert cnn["input"][t["index"]] == t["char"] and cnn["chars"][t["index"]] == t["delta"]


def test_cnn_occlusion_matches_a_manual_rerun(detector):
    url = "g00gle.com"
    cnn = detector.explain(url)["char_cnn"]
    i = cnn["top"][0]["index"]
    ids = detector.uf.encode_chars([url])
    ids[0, i] = 0
    z = float(detector.registry.models["char_cnn"].run(None, {"chars": ids})[0].ravel()[0])
    assert cnn["logit"] - z == pytest.approx(cnn["top"][0]["delta"], abs=1e-3)


def test_explanations_do_not_change_predictions(detector):
    url = "appleid.apple.com.verify-session.top/login"
    before = detector.predict(url)
    detector.explain(url)
    after = detector.predict(url)
    for b, a in zip(before["models"], after["models"]):
        assert b["probability"] == a["probability"]


def test_one_explainer_failing_is_isolated(monkeypatch, detector):
    import phishguard.explain as ex
    monkeypatch.setattr(ex, "explain_lightgbm", lambda *a: 1 / 0)
    e = detector.explain("google.com")
    assert e["lightgbm"]["status"] == "error" and "ZeroDivision" not in str(e["lightgbm"])
    assert e["logreg_char"]["status"] == "ok" and e["char_cnn"]["status"] == "ok"


def test_analyze_includes_explanations(detector):
    c = main.create_app(detector).test_client()
    d = c.post("/api/analyze", json={"url": "https://g00gle.com/login"}).get_json()
    assert set(d["explanations"]) == {"logreg_char", "lightgbm", "char_cnn"}
    assert d["timing"]["explanations_ms"] > 0
    p = c.post("/predict", json={"url": "https://g00gle.com/login"}).get_json()
    assert "explanations" not in p                     # /predict stays as it was
