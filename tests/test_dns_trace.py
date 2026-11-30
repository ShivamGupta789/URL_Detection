"""dns_trace.trace() against a fake DNS network (no real queries are sent)."""
import dns.exception
import dns.message
import dns.rcode
import dns.rrset
import pytest

import dns_trace

ROOT = ("a.root-servers.net", "198.41.0.4")
TLD_IP, NS1_IP, NS2_IP = "192.5.6.30", "192.0.2.53", "192.0.2.54"


def response(qname, *, answer=(), authority=(), additional=(), rcode=dns.rcode.NOERROR):
    r = dns.message.make_response(dns.message.make_query(qname, "A"))
    r.set_rcode(rcode)
    r.answer += [dns.rrset.from_text(*a) for a in answer]
    r.authority += [dns.rrset.from_text(*a) for a in authority]
    r.additional += [dns.rrset.from_text(*a) for a in additional]
    return r


def root_reply(q):
    return response(q, authority=[("com.", 172800, "IN", "NS", "a.gtld-servers.net.", "b.gtld-servers.net.")],
                    additional=[("a.gtld-servers.net.", 172800, "IN", "A", TLD_IP)])


def tld_reply(q):
    if q.to_text().startswith("missing"):
        return response(q, rcode=dns.rcode.NXDOMAIN)
    return response(q, authority=[("example.com.", 172800, "IN", "NS", "ns1.example.com.", "ns2.example.net.")],
                    additional=[("ns1.example.com.", 172800, "IN", "A", NS1_IP)])


def auth_reply(q):
    name = q.to_text()
    if name.startswith("www."):
        return response(q, answer=[(name, 3600, "IN", "CNAME", "edge.cdn.test.")])
    if name.startswith("v6only."):
        return response(q, authority=[("example.com.", 300, "IN", "SOA", "ns1.example.com. h.example.com. 1 2 3 4 5")])
    if name.startswith("loop."):
        return response(q, authority=[("com.", 300, "IN", "NS", "a.gtld-servers.net.")])
    return response(q, answer=[(name, 300, "IN", "A", "192.0.2.1", "192.0.2.2")])


@pytest.fixture
def network(monkeypatch):
    """Fake servers keyed by IP. Put an IP in `down` to make it time out."""
    servers = {ROOT[1]: root_reply, TLD_IP: tld_reply, NS1_IP: auth_reply, NS2_IP: auth_reply}
    state = {"down": set(), "asked": []}

    def ask(qname, ip):
        state["asked"].append(ip)
        if ip in state["down"] or ip not in servers:
            raise dns.exception.Timeout()
        return servers[ip](qname), 1.5

    monkeypatch.setattr(dns_trace, "_ask", ask)
    monkeypatch.setattr(dns_trace, "_system_ip", lambda name: NS2_IP if name == "ns2.example.net" else None)
    return state


def test_full_chain(network):
    r = dns_trace.trace("example.com", root=ROOT)
    assert r["ok"] and r["result"] == "answer"
    zones = [h["zone"] for h in r["hops"]]
    assert zones == [".", "com", "example.com"]
    root, tld, auth = r["hops"]
    assert root["kind"] == "referral" and root["next_zone"] == "com" and root["ttl"] == 172800
    assert tld["server"] == "a.gtld-servers.net" and tld["ns"] == ["ns1.example.com", "ns2.example.net"]
    assert auth["server"] == "ns1.example.com" and auth["answers"] == ["192.0.2.1", "192.0.2.2"] and auth["ttl"] == 300


def test_server_without_glue_is_found_and_used_when_the_first_is_down(network):
    network["down"].add(NS1_IP)
    r = dns_trace.trace("example.com", root=ROOT)
    assert r["ok"] and r["hops"][-1]["server"] == "ns2.example.net" and r["hops"][-1]["ip"] == NS2_IP


def test_nxdomain_at_the_registry(network):
    r = dns_trace.trace("missing.com", root=ROOT)
    assert r["ok"] and r["result"] == "nxdomain" and r["hops"][-1]["kind"] == "nxdomain"
    assert len(r["hops"]) == 2


def test_cname_alias(network):
    r = dns_trace.trace("www.example.com", root=ROOT)
    assert r["hops"][-1]["kind"] == "answer" and r["hops"][-1]["cname"] == "edge.cdn.test"
    assert r["hops"][-1]["answers"] == []


def test_no_ipv4_address(network):
    r = dns_trace.trace("v6only.example.com", root=ROOT)
    assert r["ok"] and r["result"] == "nodata"


def test_referral_loop_is_stopped(network):
    r = dns_trace.trace("loop.example.com", root=ROOT)
    assert not r["ok"] and "loop" in r["error"]


def test_unreachable_network(network):
    network["down"].update({ROOT[1]})
    r = dns_trace.trace("example.com", root=ROOT)
    assert not r["ok"] and r["hops"] == [] and "block" in r["error"]


def test_bad_name():
    r = dns_trace.trace("a" * 300 + ".com")
    assert not r["ok"]
