/* Checker page: send the link to /predict and draw the result. */
"use strict";

const THRESHOLD = window.APP.threshold;
const form = $("#form"), input = $("#url"), submit = $("#submit"), errorBox = $("#error");

const MODEL_HELP = {
  logreg_char: "Reads the link as overlapping 3-5 letter chunks and weighs each one.",
  lightgbm: "Gradient-boosted trees on 41 measured features: length, digits, brand names, TLD, ...",
  char_cnn: "A neural network that reads the raw characters, like reading the link letter by letter.",
};

/* ---------------------------------------------------------------- gauge */
const G = { cx: 120, cy: 120, r: 92, w: 16 };
const arcPoint = (p, r = G.r) => {
  const a = Math.PI * (1 - p);                       // 0 -> left, 1 -> right
  return [G.cx + r * Math.cos(a), G.cy - r * Math.sin(a)];
};
const arcPath = (p0, p1, r = G.r) => {
  const [x0, y0] = arcPoint(p0, r), [x1, y1] = arcPoint(p1, r);
  return `M${x0},${y0} A${r},${r} 0 0 1 ${x1},${y1}`;
};

function drawGauge(p, verdict) {
  const g = $("#gauge");
  [...g.children].forEach((c) => c.tagName !== "title" && c.remove());
  // zones: safe up to the threshold, phishing after it (thin, under the main track)
  g.append(
    svg("path", { d: arcPath(0, THRESHOLD, G.r + 14), stroke: "var(--good)", "stroke-width": 3, fill: "none", opacity: 0.8 }),
    svg("path", { d: arcPath(THRESHOLD, 1, G.r + 14), stroke: "var(--crit)", "stroke-width": 3, fill: "none", opacity: 0.8 }),
    svg("path", { class: "track", d: arcPath(0, 1), "stroke-width": G.w, fill: "none", "stroke-linecap": "round" }),
  );
  const len = Math.PI * G.r;
  const value = svg("path", { class: "value", d: arcPath(0, 1), "stroke-width": G.w, fill: "none",
    "stroke-linecap": "round", stroke: VERDICT_STYLE[verdict].color,
    "stroke-dasharray": len, "stroke-dashoffset": len * (1 - Math.max(p, 0.005)), style: `--len:${len}` });
  g.append(value);
  // threshold tick
  const [tx0, ty0] = arcPoint(THRESHOLD, G.r - G.w / 2 - 6), [tx1, ty1] = arcPoint(THRESHOLD, G.r + 20);
  g.append(svg("line", { x1: tx0, y1: ty0, x2: tx1, y2: ty1, stroke: "var(--muted)", "stroke-width": 2, "stroke-dasharray": "3 3" }));
  const [lx, ly] = arcPoint(THRESHOLD, G.r + 30);
  g.append(svg("text", { x: lx, y: ly, "text-anchor": "middle", text: `${Math.round(THRESHOLD * 100)}%` }));
  g.append(svg("text", { x: G.cx - G.r, y: G.cy + 20, "text-anchor": "middle", text: "0" }));
  g.append(svg("text", { x: G.cx + G.r, y: G.cy + 20, "text-anchor": "middle", text: "100" }));
  const num = svg("text", { class: "big", x: G.cx, y: G.cy - 8, "text-anchor": "middle", text: "0%" });
  g.append(num, svg("text", { class: "unit", x: G.cx, y: G.cy + 14, "text-anchor": "middle", text: "phishing risk" }));
  $("#gauge-title").textContent = `Phishing risk ${pct(p)}, threshold ${pct(THRESHOLD)}`;

  countUp(num, p);
}

function countUp(node, p) {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) { node.textContent = pct(p); return; }
  const start = performance.now(), dur = 900;
  const step = (now) => {
    const t = Math.min(1, (now - start) / dur), e = 1 - Math.pow(1 - t, 3);
    node.textContent = pct(p * e);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* ------------------------------------------------------- per-model bars */
function drawModels(data) {
  const box = $("#models");
  box.replaceChildren();
  const rows = [...data.models.map((m) => ({ ...m, help: MODEL_HELP[m.name] })),
    { name: "avg", label: "Average (final score)", probability: data.model_probability, total: true, status: "ok",
      help: `The app's score is the plain average of the ${data.aggregation.models_used.length} voting models.` }];
  for (const m of rows) {
    const ok = m.status === "ok";
    const [title, sub] = m.label.split(" (");
    const track = el("div", { class: "track-h" },
      ok ? el("div", { class: "fill", style: { width: pct(Math.max(m.probability, 0.004), 2) } }) : null,
      el("div", { class: "thr-line", style: { left: pct(THRESHOLD, 1) } }));
    const row = el("div", { class: `hbar-row${m.total ? " total" : ""}${ok ? "" : " failed"}${m.voting === false ? " nonvoting" : ""}` },
      el("div", { class: "name" }, title,
        el("small", { text: m.voting === false ? "shown only, doesn't vote" : sub ? sub.replace(")", "") : "" })),
      track,
      el("div", { class: "val", text: ok ? pct(m.probability) : m.status === "unavailable" ? "offline" : "failed" }));
    hover(row, title, ok ? [
      [m.total ? "var(--text)" : "var(--s1)", "phishing probability", pct(m.probability, 1)],
      m.ms != null ? [null, "inference time", `${m.ms.toFixed(1)} ms`] : null,
      [null, m.probability >= THRESHOLD ? "above the phishing line" : "below the phishing line", null],
      [null, m.help, null],
    ].filter(Boolean) : [[null, m.error || "This model didn't answer.", null]]);
    box.append(row);
  }
  const axis = $("#models-axis");
  axis.replaceChildren(...[0, 0.25, 0.5, 0.75, 1].map((t) => el("span", { style: { left: pct(t) }, text: pct(t) })));

  const failed = data.aggregation.models_failed;
  $("#models-note").textContent = (failed.length
    ? `${failed.length} model${failed.length > 1 ? "s" : ""} didn't answer, so the score is the average of the other ${data.aggregation.models_used.length}. The threshold was tuned for all 3, so treat this result with extra care. `
    : "") + (data.allowlisted
    ? `Average ${pct(data.model_probability)}, but ${data.domain} is a well-known site, which overrides the models (final risk 0%).`
    : data.flagged_by_rule
      ? `Average ${pct(data.probability)} is below the dashed phishing line, but the look-alike rule flags it anyway.`
      : `Dashed line = phishing threshold (${pct(THRESHOLD)}), tuned on validation data for the best F1 score.`);
}

/* ------------------------------------------------------------- result */
function show(data) {
  const v = VERDICT_STYLE[data.verdict];
  $("#verdict").className = `verdict ${data.verdict}`;
  $("#v-badge").replaceChildren(verdictIcon(data.verdict));
  $("#v-title").textContent = v.label;
  $("#v-text").textContent = data.allowlisted
    ? `${data.domain} is one of the most visited websites, so it's treated as safe.`
    : data.flagged_by_rule
      ? "It imitates a well-known brand, even though the models' score is low. Don't log in here."
      : data.verdict === "phishing"
        ? "Don't enter passwords or payment details on this site."
        : data.verdict === "suspicious"
          ? "The models score it low, but it has a strong warning sign. Double-check the address."
          : "No signs of phishing were found.";
  $("#v-url").textContent = data.url;
  $("#v-learn").href = `/learn?url=${encodeURIComponent(data.checked)}#dns`;

  $("#risk-sub").textContent = data.allowlisted
    ? "Well-known domain: the allowlist sets the risk to 0%."
    : `Average of ${data.aggregation.models_used.length} models. Flagged as phishing from ${pct(THRESHOLD)}.`;
  drawGauge(data.probability, data.verdict);
  drawModels(data);

  renderAnatomy($("#anatomy"), data.parts);
  $("#real-domain").replaceChildren(realDomainNote(data.parts));

  const reasons = $("#reasons");
  reasons.replaceChildren();
  const list = data.reasons.length ? data.reasons
    : [{ level: "info", text: "No obvious warning signs in the link itself." }];
  for (const r of list) {
    const lvl = { high: "high", medium: "medium", info: "info" }[r.level] || "info";
    reasons.append(el("li", {}, el("span", { class: `lvl ${lvl}`, text: lvl === "high" ? "danger" : lvl === "medium" ? "caution" : "info" }),
      el("span", { text: r.text })));
  }

  $("#result").hidden = false;
  $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
  Recent.add(data);
  drawRecent();
}

async function check(url) {
  errorBox.textContent = "";
  if (!url.trim()) { errorBox.textContent = "Please paste a link first."; input.focus(); return; }
  submit.disabled = true;
  submit.replaceChildren(el("span", { class: "spinner" }), "Checking");
  try {
    show(await postJSON("/predict", { url }));
  } catch (err) {
    errorBox.textContent = err.message;
  } finally {
    submit.disabled = false;
    submit.textContent = "Check link";
  }
}

/* ------------------------------------------------------ recent checks */
function drawRecent() {
  const box = $("#recent");
  const list = Recent.load();
  box.replaceChildren();
  $("#recent-clear").hidden = !list.length;
  if (!list.length) {
    box.append(el("p", { class: "empty", text: "Links you check will appear here, so you can compare their risk." }));
    return;
  }
  const head = el("div", { class: "recent-row", style: { cursor: "default", paddingBottom: "2px" } },
    el("span"),
    el("div", { style: { position: "relative", height: "16px" } },
      ...[0, THRESHOLD, 1].map((t) => el("span", {
        style: { position: "absolute", left: pct(t), transform: `translateX(${t === 0 ? "0" : t === 1 ? "-100%" : "-50%"})`,
          fontSize: "0.72rem", color: "var(--faint)", whiteSpace: "nowrap" },
        text: t === THRESHOLD ? `threshold ${pct(t)}` : pct(t) }))),
    el("span"));
  box.append(head);
  for (const r of list) {
    const v = VERDICT_STYLE[r.verdict];
    const row = el("div", { class: "recent-row", role: "button", tabindex: 0, "aria-label": `Check ${r.url} again` },
      el("span", { class: "u", text: r.url }),
      el("div", { class: "dot-track" },
        el("span", { class: "thr", style: { left: pct(THRESHOLD, 1) } }),
        el("span", { class: "dot", style: { left: pct(r.p, 1), background: v.color } })),
      el("span", { class: `tagv ${r.verdict}` }, verdictIcon(r.verdict, 14), v.label));
    hover(row, r.url, [[v.color, v.label, pct(r.p, 1)], [null, r.rule ? "flagged by the look-alike rule" : "click to check again", null]]);
    const again = () => { input.value = r.url; check(r.url); };
    row.addEventListener("click", again);
    row.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); again(); } });
    box.append(row);
  }
}

/* -------------------------------------------------------------- events */
form.addEventListener("submit", (e) => { e.preventDefault(); check(input.value); });
$$("#examples .chip").forEach((c) => c.addEventListener("click", () => { input.value = c.dataset.url; check(c.dataset.url); }));
$("#again").addEventListener("click", () => {
  $("#result").hidden = true;
  input.value = "";
  window.scrollTo({ top: 0, behavior: "smooth" });
  input.focus();
});
$("#recent-clear").addEventListener("click", () => { Recent.clear(); drawRecent(); });

const preset = new URLSearchParams(location.search).get("url");
if (preset) { input.value = preset; check(preset); }
drawRecent();
