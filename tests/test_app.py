"""
Tests for the detector and the Flask app, using the real models in artifacts/.

    python -m pytest -q
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detector import InvalidURL, PhishingDetector  # noqa: E402
from main import create_app  # noqa: E402

LEGIT = [
    "google.com",
    "https://www.github.com/login",
    "https://accounts.google.com/signin/v2/identifier",
    "https://www.paypal.com/signin",
    "amazon.in/gp/cart/view.html",
    "https://en.wikipedia.org/wiki/Phishing",
    "youtube.com/watch?v=dQw4w9WgXcQ",
    "https://secure.chase.com/web/auth/dashboard",
    "https://login.microsoftonline.com/common/oauth2/authorize",
    "https://onlinebanking.hdfcbank.com/",          # from allowlist_extra.txt
    "https://www.icicibank.com/",
    "https://www.bbc.co.uk/news",
    "https://www.mysmallbakery.com/menu",           # unknown but harmless site
    "https://www.python.org/downloads/",
    "\ufeffhttps://github.com",                      # invisible char at the start (copy-paste)
]
PHISHING = [
    "paypal-secure-login.verify-account.xyz/signin",
    "http://192.168.13.7/bank/update.php",
    "appleid.apple.com.verify-session.top/login",
    "login.microsoftonline.com.secure-auth.tk/owa",
    "amaz0n-security-alert.com/verify?id=8823",
    "dropbox.com.file-share.ga/document.php",
    "caseid100893457.firebaseapp.com",
    "http://paypal.com.account-verify.ru/login",
    "http://micros0ft-office365.com/login",
    "http://hdfc-netbanking-kyc-update.in/login.php",
    "http://hdfcbank.com.kyc-update.xyz/",
    "http://3232235777/login",                      # IP written as one decimal number
    "http://0xc0a80101/bank",                       # IP written in hex
    "http://[2001:db8::1]:8080/",                   # IPv6
    "http://user@paypal.com@evil-host.com/login",
    "https://sites.google.com/view/wellsfargo-secure-login",
    "https://bit.ly/3Abc9Zz",
]


@pytest.fixture(scope="session")
def detector():
    return PhishingDetector(ROOT / "artifacts")


@pytest.fixture(scope="session")
def client(detector):
    app = create_app(detector)
    app.config["TESTING"] = True
    return app.test_client()


# ---------------------------------------------------------------- detector
@pytest.mark.parametrize("url", LEGIT)
def test_legit_urls(detector, url):
    r = detector.predict(url)
    assert r["verdict"] == "safe" and not r["is_phishing"], r


@pytest.mark.parametrize("url", PHISHING)
def test_phishing_urls(detector, url):
    r = detector.predict(url)
    assert r["verdict"] == "phishing" and r["is_phishing"], r
    assert r["reasons"], "a phishing result should explain itself"


def test_result_shape(detector):
    r = detector.predict("paypal-secure-login.verify-account.xyz/signin")
    assert [m["name"] for m in r["models"]] == detector.model_names
    assert all(0 <= m["probability"] <= 1 for m in r["models"])
    avg = sum(m["probability"] for m in r["models"]) / len(r["models"])
    assert r["probability"] == pytest.approx(avg, abs=1e-3)
    assert r["domain"] == "verify-account.xyz"


def test_allowlist_overrides_models(detector):
    # Logistic regression alone scores this ~0.96; the allowlist makes it legit.
    r = detector.predict("https://www.paypal.com/signin")
    assert r["allowlisted"] and r["probability"] == 0.0
    assert r["models"][0]["probability"] > 0.5


def test_shared_platform_not_allowlisted(detector):
    assert not detector.predict("sites.google.com/view/paypal-login-verify")["allowlisted"]


def test_reasons(detector):
    texts = lambda u: " ".join(x["text"] for x in detector.reasons(u))
    assert "look-alike" in texts("amaz0n-security-alert.com/verify")
    assert "IP address" in texts("http://192.168.13.7/bank/update.php")
    assert ".xyz" in texts("paypal-secure-login.verify-account.xyz/signin")
    assert "paypal" in texts("paypal-secure-login.verify-account.xyz/signin")
    assert "shortener" in texts("bit.ly/3xyzabc")
    assert "HTTPS" in texts("http://example-shop.com")


@pytest.mark.parametrize("bad", [
    "", "   ", "\t\n", "hello", "localhost", "not a url.com", "exa mple.com", "example.com\x00",
    "javascript:alert(1)", "data:text/html,x", "file:///etc/passwd", "ftp://files.example.com/a",
    "mailto:a@b.com", "tel:+123456", "http://", "http:///path", "//", "@", "http://@/", "?q=1", "/path",
    "#frag", ".com", "..com", "example..com", "-.com", "exa_mple-.com", "x.y", "intranet.local",
    "http://999.1.1.1/", "http://[::zz]/", "http://[::1", "example.com:abc", "example.com:0",
    "example.com:99999999999999999999", "a" * 3000 + ".com", "<script>alert(1)</script>",
    "example.com\u200b/login", "https://exa\u200bmple.com", 123, None, True, ["a.com"],
])
def test_invalid_input(detector, bad):
    with pytest.raises(InvalidURL):
        detector.predict(bad)


def test_accepts_common_forms(detector):
    for u in ["Example.COM", "  https://example.com/  ", "http://example.com:8080/x", "sub.example.co.uk",
              "//example.com/x", "http://user:pass@example.com/", "https://münchen.de/", "https://пример.рф/",
              "http://127.0.0.1/", "http://[::1]/", "a.co"]:
        detector.predict(u)


@pytest.mark.parametrize("variant", [
    "mysmallbakery.com", "MYSMALLBAKERY.COM", "https://www.mysmallbakery.com/", "mysmallbakery.com.",
    "mysmallbakery.com/#", "mysmallbakery.com?", "mysmallbakery.com/?#", "http://mysmallbakery.com:80/",
    "https://mysmallbakery.com:443", "//mysmallbakery.com", "  mysmallbakery.com\n",
])
def test_same_site_same_score(detector, variant):
    # Different spellings of one address must get one score.
    base = detector.predict("mysmallbakery.com")["probability"]
    assert detector.predict(variant)["probability"] == pytest.approx(base, abs=1e-4)


def test_non_ascii_path_is_encoded(detector):
    r = detector.predict("https://mysmallbakery.com/路径/😀")
    assert r["checked"] == "https://mysmallbakery.com/%E8%B7%AF%E5%BE%84/%F0%9F%98%80"
    assert r["verdict"] == "safe"


@pytest.mark.parametrize("url", ["https://\u0430pple.com/login", "https://p\u0430ypal.com/signin",
                                 "https://g\u043e\u043egle.com"])
def test_homograph(detector, url):
    r = detector.predict(url)
    assert r["verdict"] in ("phishing", "suspicious")
    assert any("alphabets" in x["text"] for x in r["reasons"])


def test_pure_non_latin_domain_not_flagged_as_mixed(detector):
    assert not any("alphabets" in x["text"] for x in detector.reasons("https://münchen.de/"))
    assert not any("alphabets" in x["text"] for x in detector.reasons("https://пример.рф/"))


def test_invisible_character_message(detector):
    with pytest.raises(InvalidURL, match="invisible"):
        detector.predict("paypal.com\u200b.evil.com")


def test_deterministic(detector):
    u = "amaz0n-security-alert.com/verify?id=8823"
    assert len({detector.predict(u)["probability"] for _ in range(5)}) == 1


# ---------------------------------------------------------------- flask
def test_index(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Phishing URL Detector" in r.data and b"Is this link" in r.data


def test_predict_endpoint(client):
    r = client.post("/predict", json={"url": "paypal-secure-login.verify-account.xyz/signin"})
    assert r.status_code == 200
    assert r.get_json()["verdict"] == "phishing"


@pytest.mark.parametrize("body", [{}, {"link": "x.com"}, {"url": ""}, {"url": "hello"}, {"url": 5},
                                  {"url": None}, {"url": True}, {"url": ["a.com"]}, {"url": {"a": 1}},
                                  ["x.com"], "x.com", 42])
def test_predict_bad_json(client, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 400 and "error" in r.get_json()


@pytest.mark.parametrize("data,ctype", [("nope", "application/json"), ("{url: a.com", "application/json"),
                                        ("url=google.com", "application/x-www-form-urlencoded"),
                                        ("google.com", "text/plain"), (b'{"url":"\xff.com"}', "application/json"),
                                        ("[" * 5000 + "]" * 5000, "application/json"), ("", None)])
def test_predict_not_json(client, data, ctype):
    r = client.post("/predict", data=data, content_type=ctype)
    assert r.status_code == 400 and "error" in r.get_json()


def test_unknown_route(client):
    r = client.get("/nope")
    assert r.status_code == 404 and "error" in r.get_json()


def test_static_traversal(client):
    assert client.get("/static/css/app.css").status_code == 200
    assert client.get("/static/../main.py").status_code == 404


# ---------------------------------------------------------------- new pages / APIs
@pytest.mark.parametrize("path,text", [("/", b"Is this link"), ("/insights", b"How <span>accurate</span>"),
                                       ("/learn", b"From name to address"), ("/dashboard", b"How <span>well</span> does it work?")])
def test_pages(client, path, text):
    r = client.get(path)
    assert r.status_code == 200 and text in r.data


@pytest.mark.parametrize("asset", ["css/app.css", "js/common.js", "js/analyze.js", "js/dns.js", "js/insights.js",
                                   "js/learn.js", "js/dashboard.js"])
def test_static_assets(client, asset):
    assert client.get(f"/static/{asset}").status_code == 200


def test_reports_folder_is_not_served(client):
    """Training figures are drawn live now (insights, dashboard); nothing in reports/ is served raw."""
    for path in ("/reports/roc_curves.png", "/reports/evaluation.json", "/reports/..%2Fmain.py"):
        assert client.get(path).status_code == 404


@pytest.mark.parametrize("url", [
    "https://user:pw@login.paypal.com.secure-verify.co.uk:8443/signin?session=abc#top",
    "github.com", "http://192.168.1.4/a", "http://[::1]:8080/x", "https://münchen.de/straße",
])
def test_anatomy_joins_back(client, detector, url):
    r = client.post("/api/anatomy", json={"url": url}).get_json()
    assert "".join(p["text"] for p in r["parts"]) == detector.clean(url)


def test_anatomy_types(client):
    r = client.post("/api/anatomy", json={"url": "https://user@login.paypal.com.evil.co.uk:8443/a?b=1#c"}).get_json()
    types = [p["type"] for p in r["parts"] if p["type"] != "sep"]
    assert types == ["scheme", "userinfo", "subdomain", "domain", "suffix", "port", "path", "query", "fragment"]
    assert r["domain"] == "evil.co.uk"


def test_predict_includes_parts(client):
    r = client.post("/predict", json={"url": "g00gle.com"}).get_json()
    assert [p["type"] for p in r["parts"]] == ["domain", "sep", "suffix"]


def test_dns_api(client, monkeypatch):
    import main
    seen = []
    monkeypatch.setattr(main, "resolve", lambda host: seen.append(host) or
                        {"found": True, "ipv4": ["192.0.2.1"], "ipv6": [], "ms": 1.0, "canonical": ""})
    monkeypatch.setattr(main, "trace", lambda host: {"ok": True, "result": "answer", "hops": [{"zone": "."}]})
    r = client.post("/api/dns", json={"url": "https://WWW.GitHub.com:443/login"}).get_json()
    assert r["host"] == "www.github.com" and r["ipv4"] == ["192.0.2.1"] and seen == ["www.github.com"]
    assert r["trace"]["ok"] and r["trace"]["hops"] == [{"zone": "."}]
    r = client.post("/api/dns", json={"url": "http://user@example.org/x"}).get_json()
    assert r["host"] == "example.org"


@pytest.mark.parametrize("url", ["http://1.2.3.4/", "http://[::1]/", "http://3232235777/"])
def test_dns_api_ip_needs_no_lookup(client, url):
    r = client.post("/api/dns", json={"url": url}).get_json()
    assert r["host"] == "" and r["found"] is False


def test_dns_api_bad_input(client):
    assert client.post("/api/dns", json={"url": "hello"}).status_code == 400
    assert client.post("/api/dns", json={}).status_code == 400


def test_resolve_handles_unknown_domain():
    import main
    r = main.resolve("does-not-exist.invalid")
    assert r["found"] is False and "error" in r


def test_predict_get_not_allowed(client):
    r = client.get("/predict")
    assert r.status_code == 405 and "error" in r.get_json()


def test_body_too_large(client):
    r = client.post("/predict", json={"url": "a.com/" + "x" * 20000})
    assert r.status_code == 413 and "too large" in r.get_json()["error"]


def test_max_length_boundary(client):
    assert client.post("/predict", json={"url": "a.com/" + "x" * 2042}).status_code == 200
    assert client.post("/predict", json={"url": "a.com/" + "x" * 2043}).status_code == 400


def test_health(client):
    r = client.get("/health").get_json()
    assert r["status"] == "ok" and len(r["models"]) == 3


def test_html_is_not_injected(client):
    r = client.post("/predict", json={"url": "evil.com/<script>alert(1)</script>"})
    assert r.status_code == 200      # returned as JSON data; the page renders it with textContent
    js = "".join(client.get(f"/static/js/{f}").get_data(as_text=True)
                 for f in ("common.js", "analyze.js", "dns.js", "insights.js", "learn.js", "dashboard.js"))
    assert "textContent" in js and "innerHTML" not in js and "insertAdjacentHTML" not in js


def test_original_input_is_echoed(client):
    r = client.post("/predict", json={"url": "  HTTPS://Example.com:443/?  "}).get_json()
    assert r["url"] == "HTTPS://Example.com:443/?"
    assert r["checked"] == "https://example.com"


@pytest.mark.parametrize("url", ["g90gle.com", "g09gle.com", "g00gle.com", "gooogle.com", "googel.com",
                                 "goog1e.com", "paypa1.com", "arnazon.com", "rnicrosoft.com", "faceb00k.com",
                                 "neftlix.com", "linkedln.com", "y0utube.com", "f1ipkart.com", "whatsap.com",
                                 "amaz0n-security.com", "icic1bank.com"])
def test_typosquat_flagged_by_rule(detector, url):
    r = detector.predict(url)
    assert r["verdict"] == "phishing", r
    assert any(x.get("rule") for x in r["reasons"])


@pytest.mark.parametrize("url", ["maple.com", "ample.com", "abode.com", "purchase.com", "pineapple.com",
                                 "stream.com", "steak.com", "chose.com", "goggles.com", "doodle.com",
                                 "simple.com", "eagle.com", "binary.com", "wellness.com", "goal.com"])
def test_normal_words_not_flagged_as_lookalike(detector, url):
    r = detector.predict(url)
    assert not any(x.get("rule") for x in r["reasons"]), r["reasons"]
    assert r["verdict"] == "safe", r


def test_rule_flag_field(detector):
    r = detector.predict("g90gle.com")
    assert r["flagged_by_rule"] and r["probability"] < r["threshold"]
    assert not detector.predict("paypal-secure-login.verify-account.xyz/signin")["flagged_by_rule"]


def test_insights_is_live(client, detector):
    """The insights page shows the loaded model's feature importance and a sanity check run by this
    server, not pictures or numbers copied from training."""
    html = client.get("/insights").data.decode()
    s = detector.sanity_check()
    assert f"{s['correct']}/{s['total']}" in html and '"importance"' in html
    imp = detector.feature_importance()
    assert imp and abs(sum(f["share"] for f in detector.feature_importance(top=99)) - 1) < 1e-3
    assert {f["name"] for f in imp} <= set(detector.uf.FEATURE_NAMES)


def test_sanity_list_matches_training():
    """phishguard/sanity.py must hold exactly the links training/common.py scored."""
    import ast
    from phishguard.sanity import SANITY
    tree = ast.parse((ROOT / "training" / "common.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SANITY")
    assert ast.literal_eval(node.value) == SANITY


def test_sanity_check_uses_the_live_app(detector):
    s = detector.sanity_check()
    assert s["total"] == 22 and len(s["rows"]) == 22
    for r in s["rows"]:
        assert r["verdict"] == detector.predict(r["url"])["verdict"]


# ---------------------------------------------------------------- dashboard
def test_evaluation_api_serves_the_published_summary(client):
    import json
    d = client.get("/api/evaluation").get_json()
    assert d == json.loads((ROOT / "reports" / "evaluation.json").read_text())
    for split in ("test", "external"):
        names = [m["name"] for m in d["splits"][split]["models"]]
        assert {"logreg_char", "lightgbm", "char_cnn", "ensemble", "app"} <= set(names)


def test_evaluation_summary_matches_the_models_saved_metrics(detector):
    """The dashboard's numbers must agree with the metrics saved when the models were trained."""
    import json
    d = json.loads((ROOT / "reports" / "evaluation.json").read_text())
    saved = detector.metadata["metrics"]
    rename = {"ensemble": "final", "app": "final+allowlist"}
    for split in ("test", "external"):
        for m in d["splits"][split]["models"]:
            want = saved[split][rename.get(m["name"], m["name"])]
            assert m["metrics"]["f1"] == pytest.approx(want["f1"], abs=1e-3), (split, m["name"])
            assert m["roc_auc"] == pytest.approx(want["roc_auc"], abs=1e-3), (split, m["name"])
            c = m["confusion"]
            assert sum(c.values()) == d["splits"][split]["rows"]
    assert d["app"]["threshold"] == detector.threshold and d["app"]["models"] == detector.model_names


def test_metrics_api_measures_real_requests(detector):
    c = create_app(detector).test_client()
    empty = c.get("/api/metrics").get_json()
    assert empty["stages"] == {} and empty["requests"] == {}
    c.post("/api/analyze", json={"url": "https://secret-token-abc.example.com/login?pw=hunter2"})
    m = c.get("/api/metrics").get_json()
    assert m["requests"]["/api/analyze"] == 1 and sum(m["verdicts"].values()) == 1
    for stage in ("analyze_total", "prediction", "explanations", "model:logreg_char", "model:lightgbm", "model:char_cnn"):
        assert m["stages"][stage]["n"] == 1 and m["stages"][stage]["p50"] >= 0
    text = c.get("/api/metrics").get_data(as_text=True)
    assert "secret-token" not in text and "hunter2" not in text and "example.com" not in text


def test_dashboard_without_evaluation_still_works(detector, monkeypatch, tmp_path):
    import main
    monkeypatch.setattr(main, "EVALUATION_FILE", tmp_path / "missing.json")
    c = main.create_app(detector).test_client()
    assert b"No evaluation on this server" in c.get("/dashboard").data
    assert c.get("/api/evaluation").get_json()["code"] == "not_found"


# ---------------------------------------------------------------- deployment
def test_security_headers_on_pages_and_api(client):
    for r in (client.get("/"), client.post("/api/analyze", json={"url": "github.com"})):
        csp = r.headers["Content-Security-Policy"]
        assert "script-src 'self'" in csp and "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0]
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert r.headers["Referrer-Policy"] == "no-referrer"


@pytest.mark.parametrize("path", ["/", "/insights", "/dashboard", "/learn"])
def test_pages_have_no_inline_scripts(client, path):
    """The CSP forbids inline scripts, so page data must be non-executing JSON."""
    import re
    html = client.get(path).get_data(as_text=True)
    for tag in re.findall(r"<script\b[^>]*>", html):
        assert "src=" in tag or 'type="application/json"' in tag, tag


def test_static_files_come_from_public():
    import main
    assert main.STATIC_DIR == ROOT / "public" / "static" and (main.STATIC_DIR / "js" / "common.js").exists()


def test_module_level_app_for_gunicorn_and_vercel():
    import main
    assert main.app.name == "main" and "/api/analyze" in {r.rule for r in main.app.url_map.iter_rules()}


# ---------------------------------------------------------------- phase 7: accessibility and polish
def test_dashboard_simple_view_is_rendered_by_the_server_from_the_evaluation(client):
    """The plain-language numbers are in the HTML itself (no layout jump, works without JavaScript)."""
    import json
    import re
    ev = json.loads((ROOT / "reports" / "evaluation.json").read_text())
    html = client.get("/dashboard").get_data(as_text=True)
    app = {k: next(m for m in ev["splits"][k]["models"] if m["name"] == "app")["metrics"] for k in ("test", "external")}
    assert f"about {round(app['test']['recall'] * 10)} in 10" in html
    assert f"about {round(app['test']['fpr'] * 100)} in 100" in html
    for k in ("test", "external"):
        caught = round(app[k]["recall"] * 100)
        assert f"100 phishing links: {caught} caught, {100 - caught} missed" in html
        assert f"{app[k]['accuracy'] * 100:.1f}%" in html
    # one block per test set for each of the two cards; only the first set is visible at first
    assert len(re.findall(r'data-simple="test"\s*>', html)) == 2
    assert len(re.findall(r'data-simple="external"\s+hidden', html)) == 2


def test_live_line_is_not_announced_every_refresh(client):
    html = client.get("/dashboard").get_data(as_text=True)
    line = html.split('class="live-line"')[1].split("</p>")[0]
    assert "aria-live" not in html.split('class="live-line"')[0][-40:] and "aria-live" not in line


def test_every_page_has_a_description_link_preview_and_skip_link(client):
    for path in ("/", "/insights", "/dashboard", "/learn"):
        html = client.get(path, headers={"X-Forwarded-Proto": "https"}).get_data(as_text=True)
        assert '<meta name="description" content="' in html
        assert 'property="og:image" content="https://localhost/static/img/og.png"' in html
        assert '<a class="skip-link" href="#main">' in html and '<main id="main"' in html
    for name in ("og.png", "icon-180.png"):
        assert client.get(f"/static/img/{name}").status_code == 200


def test_unknown_page_gets_an_html_404_and_api_clients_keep_json(client):
    page = client.get("/no-such-page", headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"})
    assert page.status_code == 404 and page.mimetype == "text/html" and b"Page not found" in page.data
    for r in (client.get("/no-such-page"), client.get("/api/nope", headers={"Accept": "text/html"})):
        assert r.status_code == 404 and r.get_json()["code"] == "not_found"


def test_learn_headings_do_not_skip_levels(client):
    import re
    html = client.get("/learn").get_data(as_text=True)
    levels = [int(h) for h in re.findall(r"<h([1-6])", html)]
    assert all(b - a <= 1 for a, b in zip(levels, levels[1:]))


def test_checker_shows_a_clean_summary_and_keeps_the_full_analysis_in_a_closed_report(client):
    html = client.get("/").get_data(as_text=True)
    summary, report = html.split('<details class="report-details" id="report">')
    for part in ('id="verdict"', 'id="quick-reasons"', 'id="quick-actions"', 'id="quick-domain"'):
        assert part in summary
    report = report.split("</details>")[0]
    for stage in ("st-dns", "st-features", "st-models", "st-agg", "st-report"):
        assert f'id="{stage}"' in report
    assert "<details class=\"report-details\" id=\"report\" open" not in html     # closed until asked for
