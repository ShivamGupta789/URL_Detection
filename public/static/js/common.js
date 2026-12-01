/* Shared helpers for all pages. Everything from the user or the server is inserted
   with textContent (never as raw HTML), so a URL cannot inject markup. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const SVG_NS = "http://www.w3.org/2000/svg";
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
// Data the server rendered into the page as JSON (never executed, so inline scripts stay disabled).
function pageData() { const n = document.getElementById("page-data"); return n ? JSON.parse(n.textContent) : null; }

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k === "style") Object.assign(e.style, v);
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const c of children) if (c != null) e.append(c);
  return e;
}

function svg(tag, attrs = {}, ...children) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") e.textContent = v;
    else if (v != null) e.setAttribute(k, v);
  }
  for (const c of children) if (c != null) e.append(c);
  return e;
}

const pct = (p, digits = 0) => `${(p * 100).toFixed(digits)}%`;

/* ---- chart helpers (insights, dashboard) */
// Draw each chart at its real pixel width, so text stays readable on phones.
const widthOf = (node, fallback) => Math.max(300, Math.round(node.getBoundingClientRect().width) || fallback);

// A bar with a rounded data end (right) and a square baseline end (left).
function roundedRight(x, y, w, h, r) {
  r = Math.min(r, w, h / 2);
  return `M${x},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} H${x} Z`;
}

async function postJSON(url, body) {
  let res;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the server. Is it running?");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Server error (${res.status}).`);
  return data;
}

/* ---- tooltip: one shared element; rows = [[swatchColor|null, label, value], ...] */
const Tooltip = {
  node: null,
  show(evt, title, rows = []) {
    const t = (this.node ||= document.getElementById("tooltip"));
    t.replaceChildren(el("div", { class: "tt-title", text: title }));
    for (const [color, label, value] of rows) {
      const row = el("div", { class: "tt-row" });
      if (color) row.append(el("span", { class: "sw", style: { background: color } }));
      row.append(el("span", { text: label }));
      if (value != null) row.append(el("b", { text: value }));
      t.append(row);
    }
    t.hidden = false;
    this.move(evt);
  },
  move(evt) {
    const t = this.node;
    if (!t || t.hidden) return;
    const pad = 14, w = t.offsetWidth, h = t.offsetHeight;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + w > innerWidth - 8) x = evt.clientX - w - pad;
    if (y + h > innerHeight - 8) y = evt.clientY - h - pad;
    t.style.left = `${x}px`;
    t.style.top = `${y}px`;
  },
  hide() { if (this.node) this.node.hidden = true; },
};

function hover(node, title, rows) {
  node.addEventListener("mouseenter", (e) => Tooltip.show(e, typeof title === "function" ? title() : title,
    typeof rows === "function" ? rows() : rows));
  node.addEventListener("mousemove", (e) => Tooltip.move(e));
  node.addEventListener("mouseleave", () => Tooltip.hide());
}

/* ---- URL anatomy, shared by the checker and the learn page */
const PART_INFO = {
  scheme: { label: "scheme", name: "Scheme (protocol)",
    text: "How the browser talks to the server. https means the connection is encrypted, but phishing sites use https too." },
  userinfo: { label: "user info", name: "User info (before @)", warn: true,
    text: "Almost never used on real sites. Browsers ignore everything before the @, so attackers put a trusted name here." },
  subdomain: { label: "subdomain", name: "Subdomain",
    text: "Chosen freely by whoever owns the domain. 'paypal.com.' here does NOT make it PayPal's site." },
  domain: { label: "domain", name: "Domain (the part that matters)",
    text: "Together with the suffix, this decides who owns the site. Read it right to left from the first /." },
  suffix: { label: "TLD", name: "Top-level domain (suffix)",
    text: "The ending, like .com or .co.uk. Cheap endings (.xyz, .top, .tk) are popular with phishers." },
  ip: { label: "IP address", name: "IP address", warn: true,
    text: "A raw server address instead of a name. Real companies almost never send links like this." },
  port: { label: "port", name: "Port",
    text: "Which 'door' on the server to use. Normal websites use 443 (https) or 80 (http) and don't show it." },
  path: { label: "path", name: "Path",
    text: "Which page or file on the site. Words like /login or /verify here prove nothing about who owns the site." },
  query: { label: "query", name: "Query string",
    text: "Extra data for the page, as key=value pairs after ?. Can hide another URL to redirect you to." },
  fragment: { label: "fragment", name: "Fragment",
    text: "A position inside the page (after #). It is never sent to the server." },
};

function renderAnatomy(container, parts, { big = false } = {}) {
  container.replaceChildren();
  container.classList.toggle("big", big);
  for (const p of parts) {
    const isSep = p.type === "sep";
    const node = el("span", { class: `seg-part ${p.type} ${isSep ? "" : "c-" + p.type}` },
      el("span", { class: "t", text: p.text }),
      el("span", { class: "l", text: isSep ? " " : PART_INFO[p.type]?.label || p.type }));
    if (!isSep) hover(node, PART_INFO[p.type]?.name || p.type, [[null, PART_INFO[p.type]?.text || "", null]]);
    container.append(node);
  }
}

function realDomainNote(parts) {
  const ip = parts.find((p) => p.type === "ip");
  const dom = parts.find((p) => p.type === "domain");
  const suf = parts.find((p) => p.type === "suffix");
  const sub = parts.find((p) => p.type === "subdomain");
  const user = parts.find((p) => p.type === "userinfo");
  const box = el("div", { class: "real-domain" });
  if (ip) {
    box.append("This link goes straight to the IP address ", el("code", { text: ip.text }),
      ", with no domain name at all.");
    return box;
  }
  const real = `${dom ? dom.text : ""}${suf ? "." + suf.text : ""}`;
  box.append("The real website is ", el("code", { text: real }), ".");
  if (sub && /\./.test(sub.text) && /(com|net|org|login|secure|account)/.test(sub.text)) {
    box.append(` The “${sub.text}.” in front is just a label the owner of ${real} chose, made to look like another site.`);
  }
  if (user) box.append(` Everything before the “@” (${user.text}) is ignored by the browser.`);
  return box;
}

/* ---- recent checks, kept only in this browser */
const Recent = {
  key: "phishguard.recent",
  load() {
    try { return JSON.parse(localStorage.getItem(this.key)) || []; } catch { return []; }
  },
  add(r) {
    const list = this.load().filter((x) => x.url !== r.url);
    list.unshift({ url: r.url, verdict: r.verdict, p: r.probability, rule: r.flagged_by_rule, t: Date.now() });
    try { localStorage.setItem(this.key, JSON.stringify(list.slice(0, 8))); } catch { /* private mode */ }
  },
  clear() { try { localStorage.removeItem(this.key); } catch { /* ignore */ } },
};

const VERDICT_STYLE = {
  // color: for marks (bars, dots, rings); ink: for text, readable on every surface
  safe: { label: "Safe", color: "var(--good)", ink: "var(--good-text)" },
  suspicious: { label: "Be careful", color: "var(--warn)", ink: "var(--warn)" },
  phishing: { label: "Malicious", color: "var(--crit)", ink: "var(--crit-text)" },
};

function verdictIcon(verdict, size = 26) {
  const paths = {
    safe: "M5 12.5l4.5 4.5L19 7.5",
    suspicious: "M12 7v6M12 16.5v.5",
    phishing: "M7 7l10 10M17 7 7 17",
  };
  return svg("svg", { width: size, height: size, viewBox: "0 0 24 24", "aria-hidden": "true" },
    svg("path", { d: paths[verdict], fill: "none", stroke: "currentColor", "stroke-width": 2.6,
      "stroke-linecap": "round", "stroke-linejoin": "round" }));
}
