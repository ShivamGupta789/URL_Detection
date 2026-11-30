/* Model insights page: charts drawn as inline SVG from metadata.json metrics. */
"use strict";

const { models: MODELS, rows: ROWS, threshold: THR, n_models: N, importance: IMPORTANCE, sanity: SANITY } = window.REPORT;
const SERIES = [
  { key: "internal", label: "Internal test", color: "var(--s1)" },
  { key: "external", label: "External dataset", color: "var(--s2)" },
];
const METRIC_NAMES = { f1: "F1", accuracy: "Accuracy", precision: "Precision", recall: "Recall", roc_auc: "ROC-AUC" };
const fmt = (m, v) => (v == null ? "n/a" : m === "roc_auc" ? v.toFixed(3) : pct(v, 1));
let metric = "f1";
const SHORT = { logreg_char: "Logistic Reg.", lightgbm: "LightGBM", random_forest: "Random Forest",
  char_cnn: "Char CNN", final: `Average of ${N}`, "final+allowlist": "+ allowlist (app)" };
// Draw each chart at its real pixel width, so text stays readable on phones.
const widthOf = (node, fallback) => Math.max(300, Math.round(node.getBoundingClientRect().width) || fallback);

/* --------------------------------------------- grouped horizontal bars */
function drawComparison() {
  const chart = $("#cmp");
  const W = widthOf(chart, 760), narrow = W < 560;
  const labelW = narrow ? 118 : 210, valueW = narrow ? 48 : 56, rowH = 46, barH = 14, gap = 2, top = 8, bottom = 28;
  const plotW = W - labelW - valueW;
  const H = top + MODELS.length * rowH + bottom;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  chart.replaceChildren();
  const x = (v) => labelW + plotW * v;

  // gridlines + ticks
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    chart.append(svg("line", { class: t === 0 ? "baseline" : "gridline", x1: x(t), x2: x(t), y1: top - 4, y2: H - bottom + 4 }));
    if (!narrow || t % 0.5 === 0) chart.append(svg("text", { x: x(t), y: H - 8, "text-anchor": "middle", text: metric === "roc_auc" ? t.toFixed(2) : pct(t) }));
  }

  MODELS.forEach((m, i) => {
    const y0 = top + i * rowH + (rowH - (barH * 2 + gap)) / 2;
    const isApp = m.name === "final+allowlist";
    const [title, sub] = m.label.split(" (");
    chart.append(svg("text", { class: isApp ? "strong" : "ink", x: 0, y: y0 + barH - 1, text: narrow ? SHORT[m.name] || title : title }));
    if (sub && !narrow) chart.append(svg("text", { x: 0, y: y0 + barH * 2 + 1, "font-size": 11, text: sub.replace(")", "") }));

    const group = svg("g", { class: "bar" });
    SERIES.forEach((s, j) => {
      const v = m[s.key][metric] ?? 0;
      const y = y0 + j * (barH + gap);
      const w = Math.max(plotW * v, 1);
      // rounded data-end only (4px), square at the baseline
      group.append(svg("path", { d: roundedRight(x(0), y, w, barH, 4), fill: s.color }));
      if (isApp) {
        chart.append(svg("text", { class: "strong", x: x(0) + w + 6, y: y + barH - 3, "font-size": 11.5, text: fmt(metric, v) }));
      }
    });
    chart.append(group);
    const hit = svg("rect", { class: "hit", x: 0, y: top + i * rowH, width: W, height: rowH });
    hover(hit, m.label, () => SERIES.map((s) => [s.color, s.label, fmt(metric, m[s.key][metric])]));
    hit.addEventListener("mouseenter", () => { chart.classList.add("dim"); group.classList.add("on"); });
    hit.addEventListener("mouseleave", () => { chart.classList.remove("dim"); group.classList.remove("on"); });
    chart.append(hit);
  });

  $("#cmp-sub").textContent = {
    f1: "F1 balances catching phishing (recall) against false alarms (precision). Higher is better.",
    accuracy: "Share of links classified correctly. Higher is better.",
    precision: "Of the links flagged as phishing, how many really were. Higher = fewer false alarms.",
    recall: "Of all phishing links, how many were caught. Higher = fewer misses.",
    roc_auc: "How well the score ranks phishing above legit, at any threshold. 1.0 is perfect.",
  }[metric];
  drawTable();
}

function roundedRight(x, y, w, h, r) {
  r = Math.min(r, w, h / 2);
  return `M${x},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} H${x} Z`;
}

function drawTable() {
  const box = $("#cmp-table");
  const table = el("table", { class: "data" });
  const head = el("tr", {}, el("th", { text: "Model" }));
  for (const s of SERIES) for (const k of Object.keys(METRIC_NAMES)) head.append(el("th", { text: `${METRIC_NAMES[k]} (${s.key === "internal" ? "int." : "ext."})` }));
  table.append(el("thead", {}, head));
  const body = el("tbody");
  for (const m of MODELS) {
    const tr = el("tr", {}, el("td", { text: m.label }));
    for (const s of SERIES) for (const k of Object.keys(METRIC_NAMES)) tr.append(el("td", { text: fmt(k, m[s.key][k]) }));
    body.append(tr);
  }
  table.append(body);
  box.replaceChildren(el("div", { style: { overflowX: "auto" } }, table));
}

/* ------------------------------------------------ what each step adds */
function drawSteps() {
  const base = MODELS.filter((m) => !m.name.startsWith("final"));
  const best = base.reduce((a, b) => ((b.internal[metric] ?? 0) > (a.internal[metric] ?? 0) ? b : a));
  const steps = [
    { label: "Best single model", short: "Best model", sub: best.label.split(" (")[0], m: best },
    { label: `Average of ${N}`, short: `Avg of ${N}`, sub: "soft vote + tuned threshold", m: MODELS.find((m) => m.name === "final") },
    { label: "+ allowlist", short: "+ allowlist", sub: "top-10k domains = legit", m: MODELS.find((m) => m.name === "final+allowlist") },
  ].filter((s) => s.m);
  const chart = $("#steps");
  const W = widthOf(chart, 460), H = 270, L = 44, R = 62, T = 16, B = 52;
  const narrow = W < 420;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  chart.replaceChildren();
  const vals = steps.flatMap((s) => SERIES.map((ser) => s.m[ser.key][metric] ?? 0));
  const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.05) * 10) / 10);
  const hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.02) * 10) / 10);
  const x = (i) => L + (W - L - R) * (steps.length === 1 ? 0.5 : i / (steps.length - 1));
  const y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));

  for (let t = lo; t <= hi + 1e-9; t += 0.1) {
    chart.append(svg("line", { class: "gridline", x1: L, x2: W - R + 10, y1: y(t), y2: y(t) }));
    chart.append(svg("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end", text: metric === "roc_auc" ? t.toFixed(1) : pct(t) }));
  }
  steps.forEach((s, i) => {
    chart.append(svg("text", { class: "ink", x: x(i), y: H - B + 22, "text-anchor": i === 0 ? "start" : i === steps.length - 1 ? "end" : "middle",
      dx: i === 0 ? -12 : i === steps.length - 1 ? 12 : 0, text: narrow ? s.short : s.label }));
    if (!narrow) chart.append(svg("text", { x: x(i), y: H - B + 38, "text-anchor": "middle", "font-size": 10.5, text: s.sub }));
  });
  for (const ser of SERIES) {
    const pts = steps.map((s, i) => [x(i), y(s.m[ser.key][metric] ?? 0)]);
    chart.append(svg("polyline", { points: pts.map((p) => p.join(",")).join(" "), fill: "none", stroke: ser.color, "stroke-width": 2, "stroke-linejoin": "round" }));
    pts.forEach(([px, py], i) => {
      const dot = svg("circle", { cx: px, cy: py, r: 5, fill: ser.color, stroke: "var(--surface)", "stroke-width": 2 });
      chart.append(dot);
      const hit = svg("circle", { class: "hit", cx: px, cy: py, r: 14 });
      hover(hit, `${steps[i].label}: ${ser.label}`, [[ser.color, METRIC_NAMES[metric], fmt(metric, steps[i].m[ser.key][metric])]]);
      chart.append(hit);
    });
    const last = steps.at(-1).m[ser.key][metric];
    chart.append(svg("text", { class: "strong", x: pts.at(-1)[0] + 10, y: pts.at(-1)[1] + 4, text: fmt(metric, last) }));
  }
  const first = steps[0].m, lastM = steps.at(-1).m;
  const d = (k) => ((lastM[k][metric] - first[k][metric]) * 100).toFixed(1);
  $("#steps-sub").textContent = `${METRIC_NAMES[metric]} from the best single model to the app: ` +
    `${d("internal") >= 0 ? "+" : ""}${d("internal")} points internal, ${d("external") >= 0 ? "+" : ""}${d("external")} external.`;
}

/* ----------------------------------------------------------- data rows */
function drawRows() {
  const items = [["Training", ROWS.train], ["Validation", ROWS.val], ["Test (internal)", ROWS.test], ["External test", ROWS.external]]
    .filter(([, v]) => v);
  const chart = $("#rows");
  const W = widthOf(chart, 460), labelW = 112, valueW = 70, rowH = 40, barH = 16, T = 4;
  const H = T + items.length * rowH;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  chart.replaceChildren();
  const max = Math.max(...items.map(([, v]) => v));
  const plotW = W - labelW - valueW;
  items.forEach(([label, v], i) => {
    const y = T + i * rowH + (rowH - barH) / 2;
    const w = Math.max(plotW * v / max, 2);
    chart.append(svg("text", { class: "ink", x: 0, y: y + barH - 3, text: label }));
    chart.append(svg("path", { d: roundedRight(labelW, y, w, barH, 4), fill: "var(--s1)" }));
    chart.append(svg("text", { class: "strong", x: labelW + w + 8, y: y + barH - 3, text: v.toLocaleString() }));
  });
  chart.append(svg("line", { class: "baseline", x1: labelW, x2: labelW, y1: 0, y2: H }));
}

/* ------------------------------------------ feature importance (live) */
function drawImportance() {
  const chart = $("#importance");
  if (!IMPORTANCE.length) { chart.replaceWith(el("p", { class: "note", text: "LightGBM isn't loaded on this server." })); return; }
  const W = widthOf(chart, 460), narrow = W < 420, labelW = narrow ? 128 : 190, valueW = 52, rowH = 26, barH = 12, T = 2;
  const H = T + IMPORTANCE.length * rowH;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  chart.replaceChildren();
  const max = IMPORTANCE[0].share, plotW = W - labelW - valueW;
  IMPORTANCE.forEach((f, i) => {
    const y = T + i * rowH + (rowH - barH) / 2;
    const w = Math.max(plotW * f.share / max, 2);
    const label = narrow && f.label.length > 20 ? `${f.label.slice(0, 19)}…` : f.label;
    chart.append(svg("text", { class: "ink", x: 0, y: y + barH - 1, "font-size": 12, text: label }));
    chart.append(svg("path", { d: roundedRight(labelW, y, w, barH, 4), fill: "var(--s1)" }));
    chart.append(svg("text", { x: labelW + w + 6, y: y + barH - 1, "font-size": 11.5, text: pct(f.share, 1) }));
    const hit = svg("rect", { class: "hit", x: 0, y: T + i * rowH, width: W, height: rowH });
    hover(hit, f.label, () => [["var(--s1)", "share of split gain", pct(f.share, 1)], [null, "feature", f.name, true]]);
    chart.append(hit);
  });
  chart.append(svg("line", { class: "baseline", x1: labelW, x2: labelW, y1: 0, y2: H }));
}

/* ---------------------------------------------- sanity links (live) */
function drawSanity() {
  const table = el("table", { class: "data sanity" },
    el("thead", {}, el("tr", {}, ...["Link", "Expected", "App says (score)", ""].map((t) => el("th", { text: t })))));
  const body = el("tbody");
  for (const r of SANITY) {
    const v = VERDICT_STYLE[r.verdict];
    const why = r.allowlisted ? "allowlisted" : r.flagged_by_rule ? "rule" : "";
    body.append(el("tr", {},
      el("td", { class: "wrap" }, el("code", { text: r.url })),
      el("td", { text: r.expected }),
      el("td", {}, el("span", { style: { color: v.color, fontWeight: 600 }, text: v.label }),
        el("small", { text: `score ${pct(r.score, 0)}${why ? `, ${why}` : ""}` })),
      el("td", { text: r.correct ? "✓" : "✗ wrong", "aria-label": r.correct ? "correct" : "wrong" })));
  }
  table.append(body);
  $("#sanity").replaceChildren(table);
}

/* ------------------------------------------------------- risk scale */
function drawScale() {
  const chart = $("#scale");
  const W = widthOf(chart, 900), H = 96, L = 10, R = 10, y = 34, h = 16, narrow = W < 560;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const x = (v) => L + (W - L - R) * v;
  chart.replaceChildren(
    svg("rect", { x: x(0), y, width: x(THR) - x(0) - 1, height: h, rx: 4, fill: "var(--good)" }),
    svg("rect", { x: x(THR) + 1, y, width: x(1) - x(THR) - 1, height: h, rx: 4, fill: "var(--crit)" }),
    svg("line", { x1: x(THR), x2: x(THR), y1: y - 12, y2: y + h + 8, stroke: "var(--text)", "stroke-width": 2, "stroke-dasharray": "4 3" }),
    svg("text", { class: "strong", x: x(THR), y: y - 18, "text-anchor": "middle", text: `threshold ${pct(THR)}` }),
    svg("text", { class: "ink", x: x(THR / 2), y: y + h + 22, "text-anchor": "middle", text: narrow ? "Looks safe" : "Looks safe (unless a warning sign → Be careful)" }),
    svg("text", { class: "ink", x: x((1 + THR) / 2), y: y + h + 22, "text-anchor": "middle", text: "Likely phishing" }),
    svg("text", { x: x(0), y: y + h + 40, text: "0%" }),
    svg("text", { x: x(1), y: y + h + 40, "text-anchor": "end", text: "100%" }),
  );
}

/* --------------------------------------------------------------- wire up */
$$("#metric button").forEach((b) => b.addEventListener("click", () => {
  metric = b.dataset.m;
  $$("#metric button").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
  drawComparison();
  drawSteps();
}));
$("#cmp-table-btn").addEventListener("click", (e) => {
  const box = $("#cmp-table"), open = box.hidden;
  box.hidden = !open;
  e.target.setAttribute("aria-expanded", String(open));
  e.target.textContent = open ? "Hide table" : "Show as table";
});
function drawAll() { drawComparison(); drawSteps(); drawRows(); drawScale(); drawImportance(); }
drawSanity();
drawAll();
let lastW = innerWidth, resizeTimer;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (innerWidth !== lastW) { lastW = innerWidth; drawAll(); } }, 150);
});
