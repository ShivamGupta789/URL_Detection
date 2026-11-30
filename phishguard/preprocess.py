"""
Stage 1: validate what the user typed and rewrite it in one standard form.

Different spellings of the same address get the same score: no trailing '.', '?' or
'#', no default port (:80 / :443), '//host' -> 'host', and non-ASCII characters in
the path percent-encoded the way a browser sends them.

This is input handling for the web app only. The models apply their own training-time
preprocessing (url_features.normalize_url etc.) inside their pipelines, unchanged.
"""
import ipaddress
import re
import unicodedata
from urllib.parse import quote

MAX_URL_LEN = 2048
SCHEME_RE = re.compile(r"^([a-z][a-z0-9+.\-]*)://", re.I)
_BARE_SCHEME_RE = re.compile(r"^([a-z][a-z0-9+.\-]*):(?!\d)", re.I)     # mailto:, javascript:, ...
NON_WEB_SCHEMES = frozenset("""
    mailto javascript data file ftp ftps sftp tel sms about blob chrome edge vbscript ws wss
    magnet intent market itms-services view-source smb ssh git irc news
""".split())
_LABEL_RE = re.compile(r"^[^\W_](?:[\w-]{0,61}[^\W_])?$")   # letters/digits/-/_ , no leading/trailing -
IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
OBF_IP_RE = re.compile(r"^(0x[0-9a-f]+)(\.0x[0-9a-f]+)*$|^\d{8,10}$")  # 0xc0a80101, 3232235777
_ASCII_PRINTABLE = "".join(chr(i) for i in range(33, 127))
_NOT_A_URL = "That doesn't look like a web address, e.g. example.com/login."


class InvalidURL(ValueError):
    """The input isn't something we can check; the message is safe to show the user."""


def clean(url, extract) -> str:
    """Validate user input and return its standard form. Raises InvalidURL.

    extract: url_features._extract (host -> (subdomain, domain, suffix)), used to check
    that the host ends in a real public suffix.
    """
    if not isinstance(url, str):
        raise InvalidURL("The URL must be text.")
    url = url.strip().strip("​‌‍⁠﻿").strip()
    if not url:
        raise InvalidURL("Please enter a URL.")
    if len(url) > MAX_URL_LEN:
        raise InvalidURL(f"That URL is too long (max {MAX_URL_LEN} characters).")
    if any(ch.isspace() for ch in url) or any(unicodedata.category(ch) == "Cc" for ch in url):
        raise InvalidURL("A URL can't contain spaces or line breaks.")
    if any(unicodedata.category(ch) == "Cf" for ch in url):
        raise InvalidURL("This link contains invisible characters, a trick used to disguise "
                         "addresses. Don't trust it.")

    m = SCHEME_RE.match(url)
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
        check_host(host, extract)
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


def check_host(host, extract) -> None:
    if IPV4_RE.match(host):
        if all(int(p) <= 255 for p in host.split(".")):
            return
        raise InvalidURL(_NOT_A_URL)
    if OBF_IP_RE.match(host):                       # IP written in hex/decimal: valid, suspicious
        return
    labels = host.split(".")
    if len(labels) < 2 or len(host) > 253 or not all(_LABEL_RE.match(l) for l in labels):
        raise InvalidURL(_NOT_A_URL)
    if not extract(host)[2]:
        raise InvalidURL(f"“.{labels[-1]}” isn't a real domain ending, so this isn't a public "
                         f"web address.")


def split_authority(clean_url):
    """(scheme, userinfo, host, port, tail) of an already-cleaned URL."""
    m = SCHEME_RE.match(clean_url)
    scheme = m.group(1) if m else ""
    rest = clean_url[m.end():] if m else clean_url
    cut = re.search(r"[/?#]", rest)
    authority, tail = (rest[:cut.start()], rest[cut.start():]) if cut else (rest, "")
    userinfo, at, hostport = authority.rpartition("@")
    if hostport.startswith("["):
        close = hostport.index("]")
        host, port = hostport[:close + 1], hostport[close + 2:]
    else:
        host, _, port = hostport.partition(":")
    return scheme, (userinfo if at else None), host, port, tail


def is_ip_host(host) -> bool:
    return bool(IPV4_RE.match(host) or OBF_IP_RE.match(host) or host.startswith("["))


def dns_host(clean_url) -> str:
    """The host name a browser would look up in DNS ('' for raw IP addresses)."""
    host = split_authority(clean_url)[2]
    return "" if is_ip_host(host) else host
