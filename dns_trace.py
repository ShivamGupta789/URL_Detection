"""
Iterative DNS trace, like `dig +trace`: ask a root server, follow the referrals
to the TLD servers and then to the domain's own nameservers, and record every hop.

    trace("www.example.com") -> {"ok": True, "hops": [...], "result": "answer", ...}

Each hop is a real UDP query (TCP if the answer is truncated) with recursion turned
off, so the server answers only with what it knows itself: a referral ("ask these
servers") or the final answer.
"""
from __future__ import annotations

import random
import socket
import time

import dns.exception
import dns.flags
import dns.message
import dns.name
import dns.query
import dns.rcode
import dns.rdatatype

# The 13 root servers (from the IANA root hints file). These addresses change very rarely.
ROOT_SERVERS = {
    "a.root-servers.net": "198.41.0.4", "b.root-servers.net": "170.247.170.2",
    "c.root-servers.net": "192.33.4.12", "d.root-servers.net": "199.7.91.13",
    "e.root-servers.net": "192.203.230.10", "f.root-servers.net": "192.5.5.241",
    "g.root-servers.net": "192.112.36.4", "h.root-servers.net": "198.97.190.53",
    "i.root-servers.net": "192.36.148.17", "j.root-servers.net": "192.58.128.30",
    "k.root-servers.net": "193.0.14.129", "l.root-servers.net": "199.7.83.42",
    "m.root-servers.net": "202.12.27.33",
}
QUERY_TIMEOUT = 2.0       # per server
MAX_HOPS = 8              # root -> tld -> (sometimes a 2nd-level registry) -> domain -> ...
MAX_TRIES_PER_HOP = 3     # other servers of the same zone, if one doesn't answer


def _txt(name) -> str:
    return name.to_text().rstrip(".") or "."


def _system_ip(name: str) -> str | None:
    """IPv4 of a nameserver whose address wasn't included as glue."""
    try:
        return socket.getaddrinfo(name, 53, socket.AF_INET, socket.SOCK_DGRAM)[0][4][0]
    except (OSError, UnicodeError):
        return None


def _ask(qname, server_ip: str):
    q = dns.message.make_query(qname, dns.rdatatype.A)
    q.flags &= ~dns.flags.RD                   # iterative: don't ask the server to recurse
    start = time.perf_counter()
    resp, _ = dns.query.udp_with_fallback(q, server_ip, timeout=QUERY_TIMEOUT)
    return resp, round((time.perf_counter() - start) * 1000, 1)


def trace(host: str, root: tuple[str, str] | None = None) -> dict:
    """Follow the delegation chain for `host`. Never raises: errors end up in the result."""
    try:
        qname = dns.name.from_text(host)
    except (dns.exception.DNSException, UnicodeError, ValueError):
        return {"ok": False, "error": "This name can't be looked up.", "hops": []}

    name, ip = root or random.choice(list(ROOT_SERVERS.items()))
    servers = [(name, ip)]                     # candidates for the current zone
    zone = "."
    hops: list[dict] = []

    for _ in range(MAX_HOPS):
        resp = None
        for server_name, server_ip in servers[:MAX_TRIES_PER_HOP]:
            server_ip = server_ip or _system_ip(server_name)
            if not server_ip:
                continue
            try:
                resp, ms = _ask(qname, server_ip)
                break
            except (dns.exception.DNSException, OSError):
                continue
        if resp is None:
            return {"ok": False, "hops": hops,
                    "error": f"No nameserver for {zone} answered (the network may block direct DNS)."}

        hop = {"zone": zone, "server": server_name, "ip": server_ip, "ms": ms}
        hops.append(hop)
        rcode = resp.rcode()

        if rcode == dns.rcode.NXDOMAIN:
            hop["kind"] = "nxdomain"
            return {"ok": True, "result": "nxdomain", "hops": hops}
        if rcode != dns.rcode.NOERROR:
            hop["kind"] = "error"
            return {"ok": False, "hops": hops, "error": f"{server_name} answered {dns.rcode.to_text(rcode)}."}

        # 1. the final answer (A records, maybe behind a CNAME alias)
        a_records, cname, ttl = [], None, None
        for rrset in resp.answer:
            if rrset.rdtype == dns.rdatatype.A:
                a_records += [r.address for r in rrset]
                ttl = rrset.ttl
            elif rrset.rdtype == dns.rdatatype.CNAME and cname is None:
                cname = _txt(rrset[0].target)
                ttl = ttl if ttl is not None else rrset.ttl
        if a_records or cname:
            hop.update(kind="answer", ttl=ttl, answers=sorted(a_records)[:8], cname=cname or "")
            return {"ok": True, "result": "answer", "hops": hops}

        # 2. a referral: "I don't know, ask the nameservers for <zone>"
        ns_sets = [r for r in resp.authority if r.rdtype == dns.rdatatype.NS]
        if ns_sets:
            ns = ns_sets[0]
            next_zone = _txt(ns.name)
            names = sorted(_txt(r.target) for r in ns)
            glue = {_txt(r.name): r[0].address for r in resp.additional
                    if r.rdtype == dns.rdatatype.A}
            hop.update(kind="referral", next_zone=next_zone, ns=names[:6], ns_count=len(names), ttl=ns.ttl)
            if not ns.name.is_subdomain(dns.name.from_text(zone)) or next_zone == zone:
                return {"ok": False, "hops": hops, "error": "The servers sent a referral loop."}
            zone = next_zone
            # prefer servers we already have an address for (no extra lookup needed)
            servers = sorted(((n, glue.get(n)) for n in names), key=lambda s: s[1] is None)
            continue

        # 3. the name exists but has no IPv4 address (e.g. IPv6 only)
        hop["kind"] = "nodata"
        return {"ok": True, "result": "nodata", "hops": hops}

    return {"ok": False, "hops": hops, "error": "Too many referrals."}


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(trace(sys.argv[1] if len(sys.argv) > 1 else "google.com"), indent=2))
