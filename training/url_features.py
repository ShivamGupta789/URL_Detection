"""
url_features.py: shared URL preprocessing + hand-made features.

The training notebook writes this file, and the saved model pipelines import it
when they are unpickled. Ship this exact file next to the .joblib models in the
Flask app, or loading them will fail (or worse, silently compute different
features).
"""
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import tldextract
from sklearn.base import BaseEstimator, TransformerMixin

# Use the public-suffix snapshot bundled with tldextract; never hit the network.
_TLD = tldextract.TLDExtract(suffix_list_urls=())

_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://")
_WWW_RE = re.compile(r"^www\d{0,3}\.")
_HOST_END_RE = re.compile(r"[/?#]")
_IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_OBFUSCATED_IP_RE = re.compile(r"^(0x[0-9a-f]+)(\.0x[0-9a-f]+)*$|^\d{8,10}$")
_TOKEN_RE = re.compile(r"[^a-z0-9]+")
_SCRIPT_EXT_RE = re.compile(r"\.(php|asp|aspx|jsp|cgi|exe|zip|apk|scr|js)(\b|$)")

SUSPICIOUS_TLDS = frozenset("""
    xyz top tk ml ga cf gq buzz icu cyou rest live click link work support online site
    shop club vip monster sbs cfd zip mov country kim men loan win bid review info
""".split())

SHORTENERS = frozenset("""
    bit.ly bitly.com tinyurl.com goo.gl t.co ow.ly is.gd buff.ly rebrand.ly cutt.ly
    shorturl.at tiny.cc rb.gy s.id t.ly
""".split())

FREE_HOSTING = (
    "000webhostapp.com", "firebaseapp.com", "web.app", "github.io", "weebly.com",
    "wixsite.com", "blogspot.", "herokuapp.com", "netlify.app", "vercel.app",
    "pages.dev", "workers.dev", "glitch.me", "repl.co", "ipfs", "sites.google.com",
    "azurewebsites.net", "appspot.com", "godaddysites.com", "webflow.io",
    "square.site", "firebasestorage.googleapis.com", "r2.dev", "surge.sh", "ngrok",
)

SUSPICIOUS_WORDS = (
    "login", "log-in", "signin", "sign-in", "verify", "verification", "account",
    "update", "secure", "security", "banking", "confirm", "password", "passwd",
    "webscr", "cmd=", "ebayisapi", "wallet", "unlock", "suspend", "billing",
    "invoice", "recover", "authenticate", "session", "token", "wp-admin",
    "wp-content", "wp-includes", "admin", "bonus", "lucky", "gift", "prize",
    "claim", "airdrop",
)

BRANDS = (
    "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "google",
    "gmail", "amazon", "facebook", "instagram", "whatsapp", "netflix", "ebay",
    "chase", "wellsfargo", "bankofamerica", "hsbc", "dhl", "fedex", "usps",
    "dropbox", "docusign", "adobe", "linkedin", "coinbase", "binance", "metamask",
    "steam", "yahoo", "hdfc", "icici", "paytm", "flipkart",
)


def normalize_url(url) -> str:
    """Lowercase, drop the scheme and a leading 'www.', drop trailing '/'.

    This removes dataset artifacts (e.g. every PhiUSIIL legit URL starts with
    'https://www.') so models can't score well just by spotting them.
    """
    u = str(url).strip().lower()
    u = _SCHEME_RE.sub("", u)
    u = _WWW_RE.sub("", u)
    return u.rstrip("/")


def split_url(normalized_url: str):
    """Split a normalized URL into (host, port, rest), where rest = path?query#frag."""
    m = _HOST_END_RE.search(normalized_url)
    hostport, rest = (normalized_url[:m.start()], normalized_url[m.start():]) if m else (normalized_url, "")
    if "@" in hostport:                      # user:pass@host -> the real host is after '@'
        hostport = hostport.rsplit("@", 1)[1]
    host, _, port = hostport.partition(":")
    return host, port, rest


@lru_cache(maxsize=500_000)
def _extract(host: str):
    ext = _TLD(host)
    return ext.subdomain, ext.domain, ext.suffix


def registered_domain(url) -> str:
    """'login.paypal.com.evil.xyz/a' -> 'evil.xyz'. Used to group the train/test split."""
    host, _, _ = split_url(normalize_url(url))
    _, dom, suf = _extract(host)
    return f"{dom}.{suf}" if suf else (dom or host)


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


_LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "@": "a"})


def _unleet(s: str) -> str:
    return s.translate(_LEET).replace("rn", "m").replace("vv", "w")


def url_feature_dict(url) -> dict:
    u = normalize_url(url)
    host, port, rest = split_url(u)
    path, _, query = rest.partition("?")
    sub, dom, suf = _extract(host)
    reg = f"{dom}.{suf}" if suf else dom
    tld = suf.rsplit(".", 1)[-1] if suf else ""
    tokens = [t for t in _TOKEN_RE.split(u) if t]
    n = len(u) or 1
    digits = sum(ch.isdigit() for ch in u)
    outside_domain = sub + " " + rest  # text the attacker controls freely

    return {
        "url_len": len(u),
        "host_len": len(host),
        "path_len": len(path),
        "query_len": len(query),
        "n_dots": u.count("."),
        "n_hyphens": u.count("-"),
        "n_underscores": u.count("_"),
        "n_slashes": u.count("/"),
        "n_qmarks": u.count("?"),
        "n_equals": u.count("="),
        "n_at": u.count("@"),
        "n_ampersands": u.count("&"),
        "n_percent": u.count("%"),
        "n_tildes": u.count("~"),
        "n_digits": digits,
        "digit_ratio": digits / n,
        "n_special": sum(not ch.isalnum() for ch in u),
        "url_entropy": _entropy(u),
        "host_entropy": _entropy(host),
        "n_subdomains": len([p for p in sub.split(".") if p]),
        "host_hyphens": host.count("-"),
        "host_digits": sum(ch.isdigit() for ch in host),
        "domain_len": len(dom),
        "suffix_len": len(suf),
        "suspicious_tld": float(tld in SUSPICIOUS_TLDS),
        "is_ip": float(bool(_IPV4_RE.match(host) or _OBFUSCATED_IP_RE.match(host))),
        "has_port": float(bool(port)),
        "is_shortener": float(host in SHORTENERS or reg in SHORTENERS),
        "free_hosting": float(any(h in host for h in FREE_HOSTING)),
        "has_punycode": float("xn--" in host),
        "www_inside": float("www" in u),  # leading www. was already stripped
        "n_suspicious_words": sum(w in u for w in SUSPICIOUS_WORDS),
        "brand_outside_domain": float(any(b in outside_domain and b not in dom for b in BRANDS)),
        # 'paypal-secure-login.com', 'netflix-billing-update.com' (the real ones are exactly 'paypal', 'netflix')
        "brand_in_domain_not_exact": float(any(b in dom and dom != b for b in BRANDS)),
        # 'amaz0n-alert.com', 'paypa1.com': a brand that only appears after undoing digit swaps
        "brand_lookalike": float(any(b in _unleet(dom) and b not in dom for b in BRANDS)),
        "path_depth": len([p for p in path.split("/") if p]),
        "double_slash_in_path": float("//" in rest),
        "script_extension": float(bool(_SCRIPT_EXT_RE.search(path))),
        "n_tokens": len(tokens),
        "longest_token": max((len(t) for t in tokens), default=0),
        "mean_token_len": (sum(len(t) for t in tokens) / len(tokens)) if tokens else 0.0,
    }


FEATURE_NAMES = list(url_feature_dict("example.com").keys())


# ---------------------------------------------------------------------------
# Allowlist of well-known domains (fix for "github.com/login looks like phishing").
#
# A URL whose registered domain is in the top Tranco list is treated as legit,
# EXCEPT where attackers can put content on a well-known domain:
#   - shared platforms anyone can publish on (site builders, cloud storage, ...)
#   - redirectors / trackers that forward to any URL
#   - personal pages on ISPs and universities ('/~user')
#   - URLs that embed another URL (open redirects like google.com/url?q=https://evil)
# Those still go through the models. The lists come from looking at which
# top-10k domains actually host phishing in the training datasets.
SHARED_PLATFORM_DOMAINS = frozenset("""
    firebaseapp.com web.app github.io githubusercontent.com weebly.com wixsite.com
    blogger.com herokuapp.com netlify.app vercel.app pages.dev workers.dev
    glitch.me repl.co replit.app replit.dev azurewebsites.net appspot.com godaddysites.com
    webflow.io square.site r2.dev surge.sh ngrok.io ngrok-free.app amazonaws.com
    cloudfront.net googleusercontent.com googleapis.com windows.net 000webhostapp.com
    wordpress.com sharepoint.com dropboxusercontent.com ipfs.io cloudflare-ipfs.com
    infura-ipfs.io dweb.link pinata.cloud notion.site canva.site carrd.co framer.app
    duckdns.org ddns.net no-ip.com no-ip.org zapto.org hopto.org sytes.net freenom.com
    mybluehost.me translate.goog linktr.ee
    pantheonsite.io tw1.ru tmweb.ru beget.tech yolasite.com myportfolio.com aliyuncs.com
    plesk.page fc2.com myqcloud.com secureserver.net myhuaweicloud.com jimdosite.com
    oraclecloud.com pastebin.com run.app mystrikingly.com strikingly.com backblazeb2.com
    filesusr.com myshopify.com cloudwaysapps.com tripod.com angelfire.com freewebs.com
    webs.com cloudfunctions.net altervista.org at.ua myftpupload.com wpengine.com eu.org
    yandexcloud.net amplifyapp.com wikidot.com sa.com us.com gitbook.io webnode.page
    scw.cloud ovh.net digitaloceanspaces.com thinkific.com jotform.com sibforms.com
    dynadot.com home.pl yimg.com
    adnxs.com page.link app.link lnkd.in sendgrid.net awstrack.me adroll.com dotomi.com
    t.me twitter.com x.com vk.com
    onrender.com mooo.com wasabisys.com dyndns.org pp.ua formstack.com ru.com appdomain.cloud
    main.jp zendesk.com
    comcast.net free.fr interia.pl t-online.de libero.it sfr.fr
""".split()) | SHORTENERS

# Hosts on otherwise-trusted domains that serve user-made content.
SHARED_PLATFORM_HOSTS = (
    "sites.google.com", "docs.google.com", "drive.google.com", "spreadsheets.google.com", "forms.gle",
    "script.google.com", "storage.googleapis.com", "storage.cloud.google.com",
    "forms.office.com", "onedrive.live.com", "1drv.ms", "dl.dropboxusercontent.com",
)
_EMBEDDED_URL_RE = re.compile(r"https?(:|%3a)|//|%2f%2f|www\.")


def is_shared_platform(url) -> bool:
    host, _, _ = split_url(normalize_url(url))
    _, dom, _ = _extract(host)
    if registered_domain(url) in SHARED_PLATFORM_DOMAINS or dom == "blogspot":  # blogspot.com/.de/.co.uk/...
        return True
    return any(host == h or host.endswith("." + h) for h in SHARED_PLATFORM_HOSTS)


def is_allowlisted(url, allowlist) -> bool:
    """True if the URL is on a well-known domain and none of the exceptions above apply."""
    if registered_domain(url) not in allowlist or is_shared_platform(url):
        return False
    _, _, rest = split_url(normalize_url(url))
    return not (_EMBEDDED_URL_RE.search(rest) or "/~" in rest)


# ---------------------------------------------------------------------------
# Character encoding for the CNN (model 4). It lives here, not in char_cnn.py,
# so the Flask app can run the exported char_cnn.onnx with onnxruntime and
# never import PyTorch.
CNN_MAX_LEN = 200
CNN_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%"
_CHAR2IDX = {c: i + 2 for i, c in enumerate(CNN_ALPHABET)}  # 0 = padding, 1 = unknown char
CNN_VOCAB_SIZE = len(CNN_ALPHABET) + 2


def encode_chars(urls, max_len: int = CNN_MAX_LEN) -> np.ndarray:
    """Turn URLs into fixed-length int64 arrays of character ids."""
    out = np.zeros((len(urls), max_len), dtype=np.int64)
    for i, u in enumerate(urls):
        for j, ch in enumerate(normalize_url(u)[:max_len]):
            out[i, j] = _CHAR2IDX.get(ch, 1)
    return out


def onnx_cnn_proba(session, urls) -> np.ndarray:
    """P(phishing) from char_cnn.onnx: session = onnxruntime.InferenceSession('char_cnn.onnx')."""
    logits = session.run(None, {"chars": encode_chars(urls)})[0]
    return 1.0 / (1.0 + np.exp(-logits))


class URLNormalizer(BaseEstimator, TransformerMixin):
    """Pipeline step: raw URLs -> normalized URLs (stateless)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalize_url(u) for u in X]

    def __sklearn_is_fitted__(self):
        return True


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """Pipeline step: raw URLs -> matrix of hand-made features (stateless)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([list(url_feature_dict(u).values()) for u in X], dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES, dtype=object)

    def __sklearn_is_fitted__(self):
        return True
