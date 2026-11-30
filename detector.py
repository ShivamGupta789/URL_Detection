"""
Phishing URL detector: loads the models trained in training/ and scores URLs.

Final decision (same as training/compare_models.py, "final+allowlist"):
    1. URL on a well-known domain (allowlist.txt) and not a shared platform -> legit
    2. otherwise average P(phishing) of the models in ensemble.json
       (logreg_char, lightgbm, char_cnn) and compare it with the tuned threshold

The warning reasons are simple rules on the URL, shown to explain the result to
the user. They don't change the verdict.
"""
import importlib
import ipaddress
import json
import logging
import re
import sys
import unicodedata
import warnings
from pathlib import Path
from urllib.parse import quote

import joblib
import onnxruntime as ort

log = logging.getLogger(__name__)

MAX_URL_LEN = 2048
BASE_DIR = Path(__file__).resolve().parent
_SCHEME_RE = re.compile(r"^([a-z][a-z0-9+.\-]*)://", re.I)
_BARE_SCHEME_RE = re.compile(r"^([a-z][a-z0-9+.\-]*):(?!\d)", re.I)     # mailto:, javascript:, ...
NON_WEB_SCHEMES = frozenset("""
    mailto javascript data file ftp ftps sftp tel sms about blob chrome edge vbscript ws wss
    magnet intent market itms-services view-source smb ssh git irc news
""".split())
_LABEL_RE = re.compile(r"^[^\W_](?:[\w-]{0,61}[^\W_])?$")   # letters/digits/-/_ , no leading/trailing -
_IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_OBF_IP_RE = re.compile(r"^(0x[0-9a-f]+)(\.0x[0-9a-f]+)*$|^\d{8,10}$")  # 0xc0a80101, 3232235777
_ASCII_PRINTABLE = "".join(chr(i) for i in range(33, 127))
_NOT_A_URL = "That doesn't look like a web address, e.g. example.com/login."
_DOWNLOAD_RE = re.compile(r"\.(exe|apk|scr|msi|bat|zip|rar|7z|iso|dmg)$")

# Brands checked for look-alike domains: the ones the models know plus a few more.
EXTRA_BRANDS = ("youtube", "twitter", "telegram", "tiktok", "spotify", "walmart", "citibank",
                "americanexpress", "mastercard", "snapchat", "roblox", "discord", "irctc", "phonepe")

# Characters that look alike (or are common swaps in typo-squatting), mapped to one form.
_CONFUSABLE = str.maketrans({"0": "o", "1": "l", "i": "l", "|": "l", "!": "l", "3": "e", "4": "a",
                             "@": "a", "5": "s", "$": "s", "6": "g", "9": "g", "q": "g", "7": "t",
                             "8": "b", "2": "z"})

MODEL_LABELS = {
    "logreg_char": "Logistic Regression (character n-grams)",
    "lightgbm": "LightGBM (41 URL features)",
    "char_cnn": "Character CNN (deep learning)",
}


class InvalidURL(ValueError):
    """The input isn't something we can check; the message is safe to show the user."""


class PhishingDetector:
    def __init__(self, model_dir, extra_allowlist=None):
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "ensemble.json").exists():
            raise FileNotFoundError(
                f"No models in {self.model_dir}. Unzip phishing_models.zip there "
                f"(see README.md).")
        # The pickled pipelines refer to the module "url_features", so it must be
        # importable from the model folder (it is exported next to the models).
        if str(self.model_dir) not in sys.path:
            sys.path.insert(0, str(self.model_dir))
        self.uf = importlib.import_module("url_features")
        self.brands = tuple(dict.fromkeys((*self.uf.BRANDS, *EXTRA_BRANDS)))

        self.config = json.loads((self.model_dir / "ensemble.json").read_text())
        if self.config.get("method") != "soft_vote":
            raise ValueError(f"Unsupported ensemble method: {self.config.get('method')}")
        self.model_names = list(self.config["models"])
        self.threshold = float(self.config["threshold"])
        self.allowlist = frozenset((self.model_dir / self.config["allowlist"]).read_text().split())
        # Official sites of brands the models know (see url_features.BRANDS) that aren't in the
        # top-10k list, e.g. hdfcbank.com. Edit allowlist_extra.txt to add more.
        extra = Path(extra_allowlist) if extra_allowlist else BASE_DIR / "allowlist_extra.txt"
        if extra.exists():
            lines = (l.split("#", 1)[0].strip().lower() for l in extra.read_text().splitlines())
            self.allowlist |= frozenset(l for l in lines if l)
        meta_file = self.model_dir / "metadata.json"
        self.metadata = json.loads(meta_file.read_text()) if meta_file.exists() else {}

        self.models = {}
        for name in self.model_names:
            if name == "char_cnn":
                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                self.models[name] = ort.InferenceSession(
                    str(self.model_dir / "char_cnn.onnx"), opts, providers=["CPUExecutionProvider"])
            else:
                self.models[name] = joblib.load(self.model_dir / f"{name}.joblib")
        log.info("loaded models %s (threshold %.2f, %d allowlisted domains)",
                 self.model_names, self.threshold, len(self.allowlist))

    # ------------------------------------------------------------------ input
    def clean(self, url) -> str:
        """Validate user input and rewrite it in a standard form.

        Different spellings of the same address get the same score: no trailing
        '.', '?' or '#', no default port (:80 / :443), '//host' -> 'host', and
        non-ASCII characters in the path percent-encoded the way a browser sends
        them. Raises InvalidURL with a message that is safe to show the user.
        """
        if not isinstance(url, str):
            raise InvalidURL("The URL must be text.")
        url = url.strip().strip("\u200b\u200c\u200d\u2060\ufeff").strip()
        if not url:
            raise InvalidURL("Please enter a URL.")
        if len(url) > MAX_URL_LEN:
            raise InvalidURL(f"That URL is too long (max {MAX_URL_LEN} characters).")
        if any(ch.isspace() for ch in url) or any(unicodedata.category(ch) == "Cc" for ch in url):
            raise InvalidURL("A URL can't contain spaces or line breaks.")
        if any(unicodedata.category(ch) == "Cf" for ch in url):
            raise InvalidURL("This link contains invisible characters, a trick used to disguise "
                             "addresses. Don't trust it.")

        m = _SCHEME_RE.match(url)
        scheme = m.group(1).lower() if m else ""
        if m:
            body = url[m.end():]
        else:
            bare = _BARE_SCHEME_RE.match(url)
            if bare and bare.group(1).lower() in NON_WEB_SCHEMES:
                scheme = bare.group(1).lower()
            body = url[2:] if url.startswith("//") else url
        if scheme and scheme not in ("http", "https"):
            raise InvalidURL("Only web links (http:// or https://) can be checked.")

        cut = re.search(r"[/?#]", body)
        authority, tail = (body[:cut.start()], body[cut.start():]) if cut else (body, "")
        userinfo, _, hostport = authority.rpartition("@")
        if "@" in authority and not hostport:
            raise InvalidURL(_NOT_A_URL)
        if hostport.startswith("["):                                   # IPv6: [2001:db8::1]:8080
            close = hostport.find("]")
            host, after = hostport[:close + 1], hostport[close + 1:]
            if close < 0 or (after and not after.startswith(":")):
                raise InvalidURL(_NOT_A_URL)
            port = after[1:]
            try:
                ipaddress.IPv6Address(host[1:-1])
            except ValueError:
                raise InvalidURL(_NOT_A_URL) from None
        else:
            host, _, port = hostport.partition(":")
            host = host.lower().rstrip(".")
            self._check_host(host)
        if port:
            if not port.isdigit() or not 0 < int(port) < 65536:
                raise InvalidURL("The port number (after ':') isn't valid.")
            if (port == "80" and scheme in ("", "http")) or (port == "443" and scheme in ("", "https")):
                port = ""

        while tail.endswith(("?", "#")):
            tail = tail[:-1]
        if tail == "/":
            tail = ""
        tail = quote(tail, safe=_ASCII_PRINTABLE)           # only non-ASCII gets encoded

        return (f"{scheme}://" if scheme else "") + (f"{userinfo}@" if userinfo else "") \
            + host + (f":{port}" if port else "") + tail

    def _check_host(self, host):
        if _IPV4_RE.match(host):
            if all(int(p) <= 255 for p in host.split(".")):
                return
            raise InvalidURL(_NOT_A_URL)
        if _OBF_IP_RE.match(host):                       # IP written in hex/decimal: valid, suspicious
            return
        labels = host.split(".")
        if len(labels) < 2 or len(host) > 253 or not all(_LABEL_RE.match(l) for l in labels):
            raise InvalidURL(_NOT_A_URL)
        if not self.uf._extract(host)[2]:
            raise InvalidURL(f"\u201c.{labels[-1]}\u201d isn't a real domain ending, so this isn't a public "
                             f"web address.")

    # ---------------------------------------------------------------- scoring
    def model_scores(self, urls) -> dict:
        """P(phishing) from each model for a list of URLs: {name: array}."""
        scores = {}
        for name, model in self.models.items():
            if name == "char_cnn":
                scores[name] = self.uf.onnx_cnn_proba(model, urls).ravel()
            else:
                with warnings.catch_warnings():
                    # LightGBM was fitted on a DataFrame; the pipeline passes a plain array.
                    warnings.filterwarnings("ignore", message="X does not have valid feature names")
                    scores[name] = model.predict_proba(urls)[:, 1]
        return scores

    def predict(self, url) -> dict:
        original = url.strip() if isinstance(url, str) else url
        url = self.clean(url)
        scores = {name: float(s[0]) for name, s in self.model_scores([url]).items()}
        model_prob = sum(scores.values()) / len(scores)
        allowlisted = self.uf.is_allowlisted(url, self.allowlist)
        probability = 0.0 if allowlisted else model_prob
        reasons = self.reasons(url, allowlisted)
        # Brand look-alikes and mixed alphabets are near-certain impersonation, so these rules
        # flag the URL even when the models' average is below the threshold.
        rule_flag = not allowlisted and any(r.get("rule") for r in reasons)
        is_phishing = probability >= self.threshold or rule_flag

        if is_phishing:
            verdict = "phishing"
        elif not allowlisted and any(r["level"] == "high" for r in reasons):
            verdict = "suspicious"      # models say legit, but there is a strong warning sign
        else:
            verdict = "safe"

        return {
            "url": original,
            "checked": url,
            "normalized": self.uf.normalize_url(url),
            "domain": self.uf.registered_domain(url),
            "verdict": verdict,
            "is_phishing": bool(is_phishing),
            "flagged_by_rule": bool(rule_flag and probability < self.threshold),
            "probability": round(probability, 4),
            "model_probability": round(model_prob, 4),
            "threshold": self.threshold,
            "allowlisted": bool(allowlisted),
            "models": [{"name": n, "label": MODEL_LABELS.get(n, n), "probability": round(p, 4)}
                       for n, p in scores.items()],
            "reasons": reasons,
            "parts": self.anatomy(url),
        }

    # ---------------------------------------------------------------- reasons
    def reasons(self, url, allowlisted=False) -> list:
        """Human-readable warning signs, most serious first. level: high | medium | info."""
        uf = self.uf
        domain = uf.registered_domain(url)
        if allowlisted:
            return [{"level": "info",
                     "text": f"{domain} is a well-known website (top 10,000 most visited domains)."}]

        u = uf.normalize_url(url)
        host, port, rest = uf.split_url(u)
        path = rest.partition("?")[0]
        sub, dom, suf = uf._extract(host)
        tld = suf.rsplit(".", 1)[-1] if suf else ""
        f = uf.url_feature_dict(url)
        out = []

        def add(level, text, rule=False):
            out.append({"level": level, "text": text, **({"rule": True} if rule else {})})

        hit = _brand_lookalike([l for l in host.split(".") if l], self.brands)
        brand_lookalike = hit[0] if hit else None
        if hit:
            add("high", f"“{hit[1]}” is made to look like “{hit[0]}” (swapped, doubled "
                        f"or look-alike characters such as 0/o, 1/l, 9/g, rn/m).", rule=True)
        # Brand as its own word or the start of one ('paypal-secure', 'applesupport'), not inside
        # another word ('purchase' contains 'chase', 'pineapple' contains 'apple').
        has_brand = lambda text, b: any(t.startswith(b) for t in re.split(r"[^a-z]+", text))
        brand_in_domain = next((b for b in uf.BRANDS if has_brand(dom, b) and dom != b), None)
        if brand_in_domain:
            add("high", f"“{brand_in_domain}” is part of the domain {domain}, but it isn't "
                        f"{brand_in_domain}'s real website.")
        brand_outside = next((b for b in uf.BRANDS if has_brand(f"{sub} {rest}", b) and b not in dom), None)
        if brand_outside and brand_outside not in (brand_lookalike, brand_in_domain):
            add("high", f"“{brand_outside}” appears in the link, but the real domain is {domain}.")
        if f["is_ip"] or host.startswith("[") or _OBF_IP_RE.match(host):
            add("high", "Uses a raw IP address instead of a domain name.")
        mixed = _mixed_script_label(host)
        if mixed:
            add("high", f"\u201c{mixed}\u201d mixes letters from different alphabets (e.g. a Cyrillic "
                        f"\u201c\u0430\u201d that looks like a Latin \u201ca\u201d).", rule=True)
        elif any(ord(ch) > 127 for ch in host):
            add("info", "The domain uses non-Latin letters. Check it is the site you expect.")
        if "@" in u.split("/", 1)[0]:
            add("high", "Contains “@” before the domain: the browser ignores everything before it.")
        if f["has_punycode"]:
            add("high", "Uses an internationalized (punycode) domain, which can hide look-alike letters.")
        if f["is_shortener"]:
            add("medium", "A link shortener hides where this link really goes.")
        elif f["free_hosting"] or uf.is_shared_platform(url):
            add("medium", "Hosted on a free or shared platform where anyone can publish a page.")
        if f["suspicious_tld"]:
            add("medium", f"The .{tld} ending is cheap and often used for phishing.")
        if f["double_slash_in_path"] or re.search(r"https?(:|%3a)", rest):
            add("medium", "Contains another web address inside it (possible redirect).")
        if _DOWNLOAD_RE.search(path):
            add("medium", "Points directly to a downloadable file.")
        if port:
            add("medium", f"Uses an unusual port (:{port}).")
        words = [w for w in uf.SUSPICIOUS_WORDS if w in u and w not in dom]
        if words:
            add("medium", "Contains words common in phishing: " + ", ".join(words[:5]) + ".")
        if f["n_subdomains"] >= 3:
            add("medium", f"Has many subdomains ({f['n_subdomains']}), often used to bury the real domain.")
        if dom.replace("xn--", "").count("-") >= 2:
            add("medium", "The domain has several hyphens.")
        if f["url_len"] > 100:
            add("info", f"Very long link ({f['url_len']} characters).")
        if url.lower().startswith("http://"):
            add("info", "Not using HTTPS (the connection isn't encrypted).")
        return out

    # ---------------------------------------------------------------- anatomy
    def anatomy(self, url) -> list:
        """Split a URL into labelled parts, in order, so the page can colour them.

        Returns [{"type": ..., "text": ...}] whose texts join back into the URL.
        Types: scheme, userinfo, subdomain, domain, suffix, ip, port, path, query, fragment,
        plus "sep" for the separators between them ('://', '@', '.', ':').
        """
        url = self.clean(url)
        out = []

        def add(kind, text):
            if text:
                out.append({"type": kind, "text": text})

        m = _SCHEME_RE.match(url)
        if m:
            add("scheme", m.group(1))
            add("sep", "://")
            url = url[m.end():]
        cut = re.search(r"[/?#]", url)
        authority, tail = (url[:cut.start()], url[cut.start():]) if cut else (url, "")
        userinfo, at, hostport = authority.rpartition("@")
        if at:
            add("userinfo", userinfo)
            add("sep", "@")
        if hostport.startswith("["):
            close = hostport.index("]")
            host, port = hostport[:close + 1], hostport[close + 2:]
        else:
            host, _, port = hostport.partition(":")
        if _IPV4_RE.match(host) or _OBF_IP_RE.match(host) or host.startswith("["):
            add("ip", host)
        else:
            sub, dom, suf = self.uf._extract(host)
            add("subdomain", sub)
            if sub:
                add("sep", ".")
            add("domain", dom)
            add("sep", ".")
            add("suffix", suf)
        if port:
            add("sep", ":")
            add("port", port)
        path, hash_, fragment = tail.partition("#")
        path, q, query = path.partition("?")
        add("path", path)
        if q:
            add("query", "?" + query)
        if hash_:
            add("fragment", "#" + fragment)
        return out

    def dns_host(self, url) -> str:
        """The host name a browser would look up in DNS for this URL ('' for raw IP addresses)."""
        url = self.clean(url)
        m = _SCHEME_RE.match(url)
        authority = re.split(r"[/?#]", url[m.end():] if m else url, maxsplit=1)[0]
        hostport = authority.rpartition("@")[2]
        if hostport.startswith("["):
            return ""
        host = hostport.partition(":")[0]
        return "" if _IPV4_RE.match(host) or _OBF_IP_RE.match(host) else host

    # ------------------------------------------------------------------- info
    def info(self) -> dict:
        m = self.metadata.get("metrics", {})
        pick = lambda split: {k: m.get(split, {}).get("final+allowlist", {}).get(k)
                              for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
        return {
            "models": [{"name": n, "label": MODEL_LABELS.get(n, n)} for n in self.model_names],
            "threshold": self.threshold,
            "allowlist_size": len(self.allowlist),
            "trained_at": self.metadata.get("trained_at"),
            "rows": self.metadata.get("rows", {}),
            "synthetic_train_rows": self.metadata.get("synthetic_train_rows"),
            "sanity_correct": self.metadata.get("sanity_correct", {}).get("final+allowlist"),
            "sanity_total": 22,
            "metrics": {"internal_test": pick("test"), "external_test": pick("external")},
        }

    def report(self) -> dict:
        """Per-model test metrics from training (metadata.json), for the insights page."""
        m = self.metadata.get("metrics", {})
        order = ["logreg_char", "lightgbm", "random_forest", "char_cnn", "final", "final+allowlist"]
        labels = {**MODEL_LABELS, "random_forest": "Random Forest (not in final)",
                  "final": "Final: average of 3", "final+allowlist": "Final + allowlist (the app)"}
        keys = ("accuracy", "precision", "recall", "f1", "roc_auc")
        return {
            "models": [{"name": n, "label": labels.get(n, n),
                        "internal": {k: m.get("test", {}).get(n, {}).get(k) for k in keys},
                        "external": {k: m.get("external", {}).get(n, {}).get(k) for k in keys}}
                       for n in order if n in m.get("test", {})],
            "sanity": self.metadata.get("sanity_correct", {}),
        }


def _script(ch):
    name = unicodedata.name(ch, "")
    return name.split(" ", 1)[0] if ch.isalpha() else None


def _mixed_script_label(host):
    """Return the first domain label that mixes alphabets (Latin + Cyrillic, ...), or None."""
    for label in host.split("."):
        scripts = {_script(ch) for ch in label} - {None}
        if len(scripts) > 1:
            return label
    return None


def _confusable_form(s):
    return s.translate(_CONFUSABLE).replace("rn", "m").replace("vv", "w").replace("cl", "d")


def _skeleton(s):
    """Confusable form with repeated letters merged: g00gle, g90gle, gooogle -> gogle."""
    return re.sub(r"(.)\1+", r"\1", _confusable_form(s))


def _one_adjacent_swap(a, b):
    if len(a) != len(b):
        return False
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]


def _one_deletion(short, long):
    return len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _brand_lookalike(labels, brands):
    """(brand, label) if a domain label imitates a brand without spelling it exactly, else None.

    Catches digit/letter swaps (paypa1, g00gle, g90gle), doubled or dropped letters (gooogle,
    amazn), swapped neighbours (googel) and brand + extra words (amaz0n-security). Plain
    brand names are left to the other reasons.
    """
    for label in labels:
        sk, conf = _skeleton(label), _confusable_form(label)
        for b in brands:
            if b in label:
                continue
            bs = _skeleton(b)
            if (sk == bs
                    or (len(b) >= 5 and _confusable_form(b) in conf)
                    or (len(b) >= 5 and _one_adjacent_swap(sk, bs))
                    or (len(b) >= 6 and _one_deletion(label, b))):
                return b, label
    return None
