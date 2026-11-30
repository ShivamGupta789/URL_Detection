"""
Warning signs: simple, readable rules on the URL, shown to explain the result.

Only two of them can change the verdict (marked rule=True): a brand look-alike
(g00gle, paypa1) and a label mixing alphabets (Cyrillic 'а' in 'аpple'). These are
near-certain impersonation. All other signs are information for the user.
"""
import re
import unicodedata

from .preprocess import OBF_IP_RE

_DOWNLOAD_RE = re.compile(r"\.(exe|apk|scr|msi|bat|zip|rar|7z|iso|dmg)$")

# Brands checked for look-alike domains: the ones the models know plus a few more.
EXTRA_BRANDS = ("youtube", "twitter", "telegram", "tiktok", "spotify", "walmart", "citibank",
                "americanexpress", "mastercard", "snapchat", "roblox", "discord", "irctc", "phonepe")

# Characters that look alike (or are common swaps in typo-squatting), mapped to one form.
_CONFUSABLE = str.maketrans({"0": "o", "1": "l", "i": "l", "|": "l", "!": "l", "3": "e", "4": "a",
                             "@": "a", "5": "s", "$": "s", "6": "g", "9": "g", "q": "g", "7": "t",
                             "8": "b", "2": "z"})


def reasons(url, uf, brands, allowlisted=False) -> list:
    """Human-readable warning signs, most serious first. level: high | medium | info."""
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

    hit = brand_lookalike([l for l in host.split(".") if l], brands)
    lookalike = hit[0] if hit else None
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
    if brand_outside and brand_outside not in (lookalike, brand_in_domain):
        add("high", f"“{brand_outside}” appears in the link, but the real domain is {domain}.")
    if f["is_ip"] or host.startswith("[") or OBF_IP_RE.match(host):
        add("high", "Uses a raw IP address instead of a domain name.")
    mixed = mixed_script_label(host)
    if mixed:
        add("high", f"“{mixed}” mixes letters from different alphabets (e.g. a Cyrillic "
                    f"“а” that looks like a Latin “a”).", rule=True)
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


def _script(ch):
    name = unicodedata.name(ch, "")
    return name.split(" ", 1)[0] if ch.isalpha() else None


def mixed_script_label(host):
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


def brand_lookalike(labels, brands):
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
