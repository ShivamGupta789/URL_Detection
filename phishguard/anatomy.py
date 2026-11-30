"""URL anatomy: split a cleaned URL into labelled parts for the page to colour."""
from .preprocess import split_authority, is_ip_host


def anatomy(clean_url, extract) -> list:
    """[{"type": ..., "text": ...}] whose texts join back into the URL.

    Types: scheme, userinfo, subdomain, domain, suffix, ip, port, path, query, fragment,
    plus "sep" for the separators between them ('://', '@', '.', ':').
    """
    out = []

    def add(kind, text):
        if text:
            out.append({"type": kind, "text": text})

    scheme, userinfo, host, port, tail = split_authority(clean_url)
    if scheme:
        add("scheme", scheme)
        add("sep", "://")
    if userinfo is not None:
        add("userinfo", userinfo)
        add("sep", "@")
    if is_ip_host(host):
        add("ip", host)
    else:
        sub, dom, suf = extract(host)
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
