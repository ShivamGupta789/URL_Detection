/* "How links work" page: URL anatomy explorer + animated DNS lookup. */
"use strict";

const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* =================================================================== anatomy */
async function breakDown(url) {
  $("#a-error").textContent = "";
  try {
    const { parts } = await postJSON("/api/anatomy", { url });
    renderAnatomy($("#a-out"), parts, { big: true });
    $("#a-real").replaceChildren(realDomainNote(parts));

    const cards = $("#a-cards");
    cards.replaceChildren();
    for (const p of parts.filter((x) => x.type !== "sep")) {
      const info = PART_INFO[p.type];
      cards.append(el("div", { class: `part-card c-${p.type}` },
        el("h4", { text: info.name }),
        el("code", { text: p.text }),
        el("p", { class: info.warn ? "warn-text" : "", text: info.text })));
    }

    const q = parts.find((p) => p.type === "query");
    const box = $("#a-query");
    box.replaceChildren();
    if (q) {
      const params = [...new URLSearchParams(q.text.slice(1))];
      if (params.length) {
        const table = el("table", { class: "data" },
          el("thead", {}, el("tr", {}, el("th", { text: "Query key" }), el("th", { text: "Value (decoded)", style: { textAlign: "left" } }))));
        const body = el("tbody");
        for (const [k, v] of params) {
          const hidden = /^(https?:|\/\/|www\.)/i.test(v);
          body.append(el("tr", {}, el("td", { text: k }),
            el("td", { style: { textAlign: "left", fontFamily: "var(--mono)", wordBreak: "break-all" } },
              v, hidden ? el("span", { class: "lvl medium", style: { marginLeft: "8px" }, text: "another link" }) : null)));
        }
        table.append(body);
        box.append(el("h4", { style: { margin: "20px 0 0" }, text: "Query parameters" }), table);
      }
    }
  } catch (err) {
    $("#a-error").textContent = err.message;
  }
}

$("#a-form").addEventListener("submit", (e) => { e.preventDefault(); breakDown($("#a-url").value); });
$$("#a-examples .chip").forEach((c) => c.addEventListener("click", () => {
  $("#a-url").value = c.dataset.url;
  breakDown(c.dataset.url);
}));

/* ======================================================================= DNS */
const NODES_WIDE = {
  browser: { x: 115, y: 200, title: "Your browser", sub: "you, on your device", icon: "laptop" },
  resolver: { x: 440, y: 200, title: "DNS resolver", sub: "ISP / 8.8.8.8 / 1.1.1.1", icon: "search" },
  root: { x: 780, y: 56, title: "Root server", sub: "knows every TLD", icon: "globe" },
  tld: { x: 780, y: 200, title: ".com server", sub: "TLD registry", icon: "list" },
  auth: { x: 780, y: 344, title: "Nameserver", sub: "for the domain", icon: "server" },
  web: { x: 440, y: 384, title: "Web server", sub: "the website itself", icon: "server" },
};
// Phones: two columns, nodes stacked vertically.
const NODES_NARROW = {
  browser: { x: 100, y: 50 }, web: { x: 300, y: 50 }, resolver: { x: 100, y: 290 },
  root: { x: 300, y: 170 }, tld: { x: 300, y: 290 }, auth: { x: 300, y: 410 },
};
let NODES = NODES_WIDE, NW = 200, NH = 70, VIEW_W = 900;
function pickLayout() {
  const narrow = $("#d-svg").getBoundingClientRect().width < 600;
  VIEW_W = narrow ? 400 : 900;
  NW = narrow ? 186 : 200;
  NH = narrow ? 64 : 70;
  NODES = narrow
    ? Object.fromEntries(Object.entries(NODES_WIDE).map(([k, n]) => [k, { ...n, ...NODES_NARROW[k] }]))
    : NODES_WIDE;
  $("#d-svg").setAttribute("viewBox", narrow ? "0 0 400 470" : "0 0 900 440");
  return narrow;
}
const LINKS = [["browser", "resolver"], ["resolver", "root"], ["resolver", "tld"], ["resolver", "auth"], ["browser", "web"]];
const ICONS = {
  laptop: "M-11 -6h22v13h-22z M-15 10h30",
  search: "M-3 -3m-7 0a7 7 0 1 0 14 0a7 7 0 1 0 -14 0 M2 2l7 7",
  globe: "M0 0m-10 0a10 10 0 1 0 20 0a10 10 0 1 0 -20 0 M-10 0h20 M0 -10c-5 5 -5 15 0 20 M0 -10c5 5 5 15 0 20",
  list: "M-9 -7h18 M-9 0h18 M-9 7h18",
  server: "M-10 -10h20v8h-20z M-10 2h20v8h-20z M-6 -6h1 M-6 6h1",
};

const dns = { steps: [], i: -1, playing: false, speed: 1, token: 0, nodes: {}, links: {} };

function buildStage() {
  const narrow = pickLayout();
  const s = $("#d-svg");
  s.replaceChildren();
  for (const [a, b] of LINKS) {
    const A = NODES[a], B = NODES[b];
    const line = svg("line", { class: "link", x1: A.x, y1: A.y, x2: B.x, y2: B.y });
    dns.links[`${a}-${b}`] = dns.links[`${b}-${a}`] = line;
    s.append(line);
  }
  for (const [key, n] of Object.entries(NODES)) {
    const g = svg("g", { class: "node", transform: `translate(${n.x},${n.y})` },
      svg("rect", { x: -NW / 2, y: -NH / 2, width: NW, height: NH, rx: 12 }),
      svg("path", { class: "ico", d: ICONS[n.icon], transform: `translate(${narrow ? -68 : -74},0)` }),
      svg("text", { x: narrow ? -46 : -50, y: -4, text: n.title }),
      svg("text", { class: "small", x: narrow ? -46 : -50, y: 16, text: n.sub }));
    g.dataset.key = key;
    dns.nodes[key] = g;
    s.append(g);
  }
  dns.packet = svg("g", { class: "packet", opacity: 0 }, svg("circle", { r: 9, fill: "var(--s1)" }));
  dns.bubble = svg("g", { class: "bubble", opacity: 0 }, svg("rect", { rx: 8, height: 30 }), svg("text", { y: 20 }));
  s.append(dns.packet, dns.bubble);
}

/* Node captions. With a real trace they show the actual servers that answered. */
const short = (t, n = 22) => (t.length > n ? t.slice(0, n - 1) + "…" : t);
function setNodeLabels(labels) {
  for (const [key, [title, sub]] of Object.entries(labels)) {
    const [t, st] = dns.nodes[key].querySelectorAll("text");
    if (title) t.textContent = short(title, 18);
    if (sub) st.textContent = short(sub);
  }
}

function nodeLabels(tld, domain, hops) {
  const labels = { tld: [`.${tld} server`, null], auth: [null, `for ${domain}`] };
  for (const h of hops || []) {
    const node = nodeFor(h.zone, domain);
    if (node === "root") labels.root = [null, h.server];
    if (node === "tld" && !labels.tld[1]) labels.tld = [`.${h.zone} server`, h.server];
    if (node === "auth") labels.auth = [null, h.server];
  }
  return labels;
}

// Which box in the diagram a zone belongs to: the root, a registry (.com, .uk, .co.uk), or the domain itself.
function nodeFor(zone, domain) {
  if (zone === ".") return "root";
  return zone === domain || zone.endsWith("." + domain) ? "auth" : "tld";
}

const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
function ttlText(sec) {
  if (sec == null) return "";
  if (sec >= 86400) return plural(Math.round(sec / 86400), "day");
  if (sec >= 3600) return plural(Math.round(sec / 3600), "hour");
  if (sec >= 60) return plural(Math.round(sec / 60), "minute");
  return plural(sec, "second");
}
const zoneName = (z) => (z === "." ? "the root" : `.${z}`);

/* Steps from the real trace: one question + one reply per server that was asked. */
function traceSteps(host, domain, hops) {
  const steps = [];
  hops.forEach((h, i) => {
    const node = nodeFor(h.zone, domain);
    const who = [b(h.server), ` (${h.ip})`];
    steps.push({ from: "resolver", to: node, kind: "q", bubble: `A? ${host}`,
      text: i === 0
        ? ["The resolver starts at the top and asks the root server ", ...who, ", one of 13. It asks “just tell me what you know”, without searching further."]
        : ["The resolver asks ", ...who, ", a server for ", code(zoneName(h.zone)), "."] });
    const took = `${h.ms} ms`;
    if (h.kind === "referral") {
      const more = h.ns_count > 1 ? ` (+${h.ns_count - 1} more)` : "";
      steps.push({ from: node, to: "resolver", kind: "a", bubble: `ask ${h.ns[0]}${more}`,
        text: [`Reply in ${took}: “I don't know ${host}, but ${plural(h.ns_count, "server")} handle `, code(h.next_zone), ": ",
          code(h.ns.slice(0, 3).join(", ") + (h.ns_count > 3 ? ", …" : "")), `.” Resolvers may remember this for ${ttlText(h.ttl)}.`] });
    } else if (h.kind === "answer" && h.answers.length) {
      steps.push({ from: node, to: "resolver", kind: "a", bubble: `${host} = ${h.answers[0]}`,
        text: [`Final answer in ${took}: `, code(h.answers.slice(0, 3).join(", ")),
          h.answers.length > 3 ? ` and ${h.answers.length - 3} more` : "",
          `. It may be cached for ${ttlText(h.ttl)} (the TTL).`] });
    } else if (h.kind === "answer") {
      steps.push({ from: node, to: "resolver", kind: "a", bubble: `alias for ${h.cname}`,
        text: [`Reply in ${took}: `, code(host), " is an alias (CNAME) for ", code(h.cname),
          ". The resolver repeats the lookup for that name (not drawn) to get the IP address."] });
    } else if (h.kind === "nxdomain") {
      steps.push({ from: node, to: "resolver", kind: "a", fail: true, bubble: "NXDOMAIN: no such name",
        text: node === "auth"
          // The domain exists; its own nameserver says this particular name doesn't.
          ? [`Reply in ${took}: `, code("NXDOMAIN"), ". ", code(h.zone), " exists, but its own nameserver says there is no name ",
            code(host), " (a mistyped or removed subdomain)."]
          // The registry for the ending has no such domain registered (or it was taken down).
          : [`Reply in ${took}: `, code("NXDOMAIN"), `. The ${zoneName(h.zone)} registry has no domain `, code(domain),
            ". It was never registered, or has been removed. Taken-down phishing domains end here."] });
    } else {
      steps.push({ from: node, to: "resolver", kind: "a", fail: true, bubble: "no IPv4 address",
        text: [`Reply in ${took}: the name exists, but has no IPv4 address.`] });
    }
  });
  return steps;
}

/* Textbook steps, used when this server can't reach the DNS servers directly. */
function modelSteps(host, tld, domain) {
  return [
    { from: "resolver", to: "root", kind: "q", bubble: `where is ${host}?`,
      text: ["The resolver doesn't know either, so it starts at the top: one of the 13 ", b("root servers"), "."] },
    { from: "root", to: "resolver", kind: "a", bubble: `ask the .${tld} servers`,
      text: ["The root server only knows who runs each top-level domain: ", code(`ask the .${tld} servers`), "."] },
    { from: "resolver", to: "tld", kind: "q", bubble: `where is ${host}?`,
      text: ["The resolver asks the ", b(`.${tld} TLD server`), "."] },
    { from: "tld", to: "resolver", kind: "a", bubble: `ask ${domain}'s nameserver`,
      text: ["The TLD server knows which nameserver is responsible for ", code(domain), " (set by whoever registered it)."] },
    { from: "resolver", to: "auth", kind: "q", bubble: `where is ${host}?`,
      text: ["Finally the resolver asks the ", b("authoritative nameserver"), " for ", code(domain), "."] },
  ];
}

function makeSteps(host, tld, domain, path, res) {
  const ip = res.found ? (res.ipv4[0] || res.ipv6[0]) : null;
  const tr = res.trace || {};
  const real = tr.ok && tr.hops.length;
  const steps = [
    { at: "browser", text: ["Your browser checks its own cache and the computer's cache for ", code(host), ". Not found, so it has to ask."],
      bubble: `cache: ${host}? miss` },
    { from: "browser", to: "resolver", kind: "q", bubble: `where is ${host}?`,
      text: ["The browser asks the ", b("DNS resolver"), " (run by your ISP, or a public one like 8.8.8.8): ", code(`A? ${host}`)] },
  ];
  steps.push(...(real ? traceSteps(host, domain, tr.hops) : modelSteps(host, tld, domain)));

  if (!res.found) {
    if (!real || tr.result === "answer") {
      steps.push({ from: "auth", to: "resolver", kind: "a", fail: true, bubble: "NXDOMAIN: no such name",
        text: ["The answer is ", code("NXDOMAIN"), ": the name doesn't exist. Taken-down phishing domains end here."] });
    }
    steps.push({ from: "resolver", to: "browser", kind: "a", fail: true, bubble: "NXDOMAIN",
      text: ["The browser shows “This site can't be reached”. No page is loaded."] });
    return steps;
  }
  if (!real) {
    steps.push({ from: "auth", to: "resolver", kind: "a", bubble: `${host} = ${ip}`,
      text: ["The nameserver answers with the IP address: ", code(ip), "."] });
  }
  steps.push(
    { from: "resolver", to: "browser", kind: "a", bubble: ip,
      text: ["The resolver passes ", code(ip), " back and ", b("caches"), ` it, so the next lookup skips steps 3 to ${steps.length}.`] },
    { from: "browser", to: "web", kind: "q", bubble: `connect ${ip}:443, GET ${path}`,
      text: ["Now the browser connects to ", code(ip), " (TCP + TLS handshake) and requests ", code(path), "."] },
    { from: "web", to: "browser", kind: "a", bubble: "200 OK + the page",
      text: ["The web server sends the page back. DNS only found the address. It says nothing about whether the site is safe."] },
  );
  return steps;
}

const code = (t) => el("code", { text: t });
const b = (t) => el("b", { text: t });

function renderStepList() {
  const list = $("#d-steps");
  list.replaceChildren(...dns.steps.map((s) => el("li", {}, el("span", {}, ...s.text))));
}

function markStep(i) {
  $$("#d-steps li").forEach((li, j) => {
    li.classList.toggle("done", j < i);
    li.classList.toggle("now", j === i);
  });
  const now = $$("#d-steps li")[i];
  if (now && window.innerWidth > 860) now.scrollIntoView({ block: "nearest", behavior: REDUCED ? "auto" : "smooth" });
}

function showBubble(x, y, text) {
  const t = dns.bubble.querySelector("text"), r = dns.bubble.querySelector("rect");
  t.textContent = text.length > 46 ? text.slice(0, 45) + "…" : text;
  const w = t.textContent.length * 8.5 + 20;
  const bx = Math.min(Math.max(x - w / 2, 4), VIEW_W - 4 - w);
  r.setAttribute("width", w);
  r.setAttribute("x", bx);
  t.setAttribute("x", bx + 10);
  dns.bubble.setAttribute("transform", `translate(0,${y - 56})`);
  dns.bubble.setAttribute("opacity", 1);
}

function wait(ms, token) {
  return new Promise((resolve, reject) => setTimeout(() => (token === dns.token ? resolve() : reject("stale")), ms));
}

function tween(from, to, dur, token, onFrame) {
  if (REDUCED) { onFrame(1); return Promise.resolve(); }
  return new Promise((resolve, reject) => {
    const start = performance.now();
    const frame = (now) => {
      if (token !== dns.token) return reject("stale");
      const t = Math.min(1, (now - start) / dur);
      onFrame(t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
      if (t < 1) requestAnimationFrame(frame); else resolve();
    };
    requestAnimationFrame(frame);
  });
}

async function runStep(i, token) {
  const s = dns.steps[i];
  markStep(i);
  Object.values(dns.nodes).forEach((n) => n.classList.remove("active"));
  Object.values(dns.links).forEach((l) => l.classList.remove("active"));
  if (s.at) {
    const n = NODES[s.at];
    dns.nodes[s.at].classList.add("active");
    dns.packet.setAttribute("opacity", 0);
    showBubble(n.x, n.y, s.bubble);
    await wait(1100 / dns.speed, token);
    return;
  }
  const A = NODES[s.from], B = NODES[s.to];
  dns.nodes[s.from].classList.add("active");
  dns.links[`${s.from}-${s.to}`].classList.add("active");
  dns.packet.querySelector("circle").setAttribute("fill", s.kind === "q" ? "var(--s1)" : "var(--s2)");
  dns.packet.setAttribute("opacity", 1);
  await tween(0, 1, 1100 / dns.speed, token, (t) => {
    const x = A.x + (B.x - A.x) * t, y = A.y + (B.y - A.y) * t;
    dns.packet.setAttribute("transform", `translate(${x},${y})`);
    showBubble(x, y, s.bubble);
  });
  dns.nodes[s.from].classList.remove("active");
  dns.nodes[s.from].classList.add("done");
  dns.nodes[s.to].classList.add(s.fail ? "fail" : "active");
  await wait(650 / dns.speed, token);
}

async function prepare() {
  $("#d-error").textContent = "";
  $("#d-answer").hidden = true;
  const url = $("#d-url").value;
  const [dnsRes, anat] = await Promise.all([postJSON("/api/dns", { url }), postJSON("/api/anatomy", { url })]);
  if (!dnsRes.host) throw new Error(dnsRes.error || "No domain name to look up.");
  const suffix = anat.parts.find((p) => p.type === "suffix")?.text || "com";
  const tld = suffix.split(".").pop();
  const path = anat.parts.find((p) => p.type === "path")?.text || "/";
  reset();
  dns.domain = anat.domain;
  dns.labels = nodeLabels(tld, anat.domain, dnsRes.trace?.ok ? dnsRes.trace.hops : null);
  setNodeLabels(dns.labels);
  dns.steps = makeSteps(dnsRes.host, tld, anat.domain, path, dnsRes);
  dns.result = dnsRes;
  renderStepList();
}

function showAnswer() {
  const r = dns.result, box = $("#d-answer"), tr = r.trace || {};
  box.replaceChildren();
  if (r.found) {
    box.append(el("b", { text: "Real answer: " }), code(r.host), " → ");
    [...r.ipv4, ...r.ipv6].slice(0, 4).forEach((ip, i) => box.append(i ? ", " : "", code(ip)));
    const more = r.ipv4.length + r.ipv6.length - 4;
    if (more > 0) box.append(` and ${more} more`);
    box.append(el("div", { class: "note", text:
      `${r.ipv4.length} IPv4 and ${r.ipv6.length} IPv6 addresses. Big sites return several so traffic can be shared between servers.` +
      (r.canonical ? ` The name is an alias (CNAME) for ${r.canonical}.` : "") }));
  } else {
    box.append(el("b", { text: "Real answer: " }), r.error);
  }

  if (tr.ok && tr.hops.length) {
    const total = tr.hops.reduce((t, h) => t + h.ms, 0);
    const reply = (h) => h.kind === "referral" ? `go to ${h.next_zone} (${plural(h.ns_count, "server")})`
      : h.kind === "answer" ? (h.answers.length ? h.answers.slice(0, 2).join(", ") + (h.answers.length > 2 ? ", …" : "") : `alias → ${h.cname}`)
        : h.kind === "nxdomain" ? (nodeFor(h.zone, dns.domain) === "auth" ? "NXDOMAIN (no such name in this domain)"
          : "NXDOMAIN (domain not registered)") : "no IPv4 address";
    const body = el("tbody", {}, ...tr.hops.map((h, i) => el("tr", {},
      el("td", { text: String(i + 1) }),
      el("td", { class: "mono", text: zoneName(h.zone) }),
      el("td", { class: "mono", text: h.server }),
      el("td", { class: "mono wrap", text: reply(h) }),
      el("td", { text: h.ttl != null ? ttlText(h.ttl) : "–" }),
      el("td", { text: `${h.ms} ms` }))));
    box.append(
      el("h4", { class: "trace-title", text: "The real path this lookup took" }),
      el("div", { class: "table-scroll" }, el("table", { class: "data trace" },
        el("thead", {}, el("tr", {}, ...["#", "Zone", "Server asked", "Reply", "Cache (TTL)", "Time"].map((t) => el("th", { text: t })))),
        body)),
      el("div", { class: "note", text: (r.cached
        ? `Traced by this server ${r.cached_age_s} s ago (results are reused for 5 minutes), one query per hop: ${Math.round(total)} ms in total. `
        : `Traced live by this server just now, one query per hop: ${Math.round(total)} ms in total. `) +
        "A resolver usually has the root and TLD replies cached already, so in practice only the last hop is needed." }));
    const last = tr.hops[tr.hops.length - 1], parent = tr.hops[tr.hops.length - 2];
    const ns = (last.kind === "referral" ? last.ns : parent?.ns) || [];
    if (ns.some((n) => /park/i.test(n))) {
      box.append(el("div", { class: "note warn-text", text:
        `Its nameservers (${ns[0]}, …) belong to a domain-parking service: the domain has no real website of its own and is usually for sale or showing ads.` }));
    }
  } else if (tr.error) {
    box.append(el("div", { class: "note", text:
      `The step-by-step trace wasn't possible (${tr.error}), so the steps above show the usual route. The final answer is still real.` }));
  }
  box.hidden = false;
}

async function play() {
  const token = ++dns.token;
  dns.playing = true;
  try {
    for (dns.i = Math.max(dns.i + 1, 0); dns.i < dns.steps.length; dns.i++) await runStep(dns.i, token);
    finish();
  } catch (e) {
    if (e !== "stale") throw e;
  } finally {
    if (token === dns.token) dns.playing = false;
  }
}

async function stepOnce() {
  if (dns.playing) { dns.token++; dns.playing = false; }
  if (!dns.steps.length) { await prepare(); }
  if (dns.i + 1 >= dns.steps.length) return;
  dns.i++;
  const token = ++dns.token;
  try {
    await runStep(dns.i, token);
    if (dns.i === dns.steps.length - 1) finish();
  } catch (e) { if (e !== "stale") throw e; }
}

function finish() {
  markStep(dns.steps.length);
  dns.bubble.setAttribute("opacity", 0);
  dns.packet.setAttribute("opacity", 0);
  showAnswer();
}

function reset() {
  dns.token++;
  dns.playing = false;
  dns.i = -1;
  buildStage();
  markStep(-1);
}

$("#d-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("#d-play");
  btn.disabled = true;
  try {
    await prepare();
    play();
  } catch (err) {
    $("#d-error").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
});
$("#d-step").addEventListener("click", () => stepOnce().catch((err) => { $("#d-error").textContent = err.message; }));
$("#d-reset").addEventListener("click", () => { reset(); dns.steps = []; $("#d-steps").replaceChildren(); $("#d-answer").hidden = true; });
$$("#d-speed button").forEach((btn) => btn.addEventListener("click", () => {
  dns.speed = Number(btn.dataset.s);
  $$("#d-speed button").forEach((o) => o.setAttribute("aria-pressed", String(o === btn)));
}));

/* ----------------------------------------------------------------- start */
buildStage();
let lastNarrow = VIEW_W === 400;
addEventListener("resize", () => {
  const narrow = $("#d-svg").getBoundingClientRect().width < 600;
  if (narrow !== lastNarrow) {
    lastNarrow = narrow;
    reset();
    if (dns.labels) setNodeLabels(dns.labels);
  }
});
const preset = new URLSearchParams(location.search).get("url");
if (preset) {
  $("#a-url").value = preset;
  $("#d-url").value = preset;
}
breakDown($("#a-url").value);
if (preset && location.hash === "#dns") {
  prepare().then(play).catch((err) => { $("#d-error").textContent = err.message; });
}
