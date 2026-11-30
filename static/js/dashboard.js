/* Dashboard: live timings from /api/metrics (refreshed every 5 s) and the evaluation summary
   from reports/evaluation.json (written by training/evaluate_ensembles.py --publish).
   Every number on this page comes from one of those two sources. */
"use strict";

const EV = window.EVALUATION;
// Fixed colour per model, never per rank (validated for colour-vision deficiency on the dark surface).
const COLOR = { logreg_char: "var(--s1)", lightgbm: "var(--s2)", char_cnn: "#9887ef", ensemble: "#00a888",
  random_forest: "#d28e05", app: "var(--text)" };
const STAGES = [
  ["analyze_total", "Whole analysis", "the /api/analyze request"],
  ["prediction", "Prediction", "all models, combining, rules"],
  ["model:logreg_char", "Logistic Regression", "one model"],
  ["model:lightgbm", "LightGBM", "one model"],
  ["model:char_cnn", "Character CNN", "one model"],
  ["model:random_forest", "Random Forest", "one model, not voting"],
  ["explanations", "Explanations", "per-model contributions"],
  ["dns_resolve", "DNS lookup", "system resolver"],
  ["dns_trace", "DNS trace", "root → TLD → nameserver"],
];
const fmtMs = (v) => (v == null ? "–" : v < 10 ? v.toFixed(1) : Math.round(v).toLocaleString("en-US"));
const num = (v) => v.toLocaleString("en-US");
const f3 = (v) => (v == null ? "–" : v.toFixed(3));

function uptime(s) {
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d ? `${d}d ${h}h` : h ? `${h}h ${m}m` : `${m}m ${s % 60}s`;
}

/* ======================================================== simple view */
// Plain words for people who aren't data scientists. All numbers come from the evaluation
// summary (the full app: models + allowlist) or from this server's live timings.
let simpleSplit = "test";
const PLAIN = {
  logreg_char: ["Logistic Regression", "reads short letter patterns in the link"],
  lightgbm: ["LightGBM", "checks 41 clues: length, brand names, risky endings, …"],
  random_forest: ["Random Forest", "checks the same 41 clues"],
  char_cnn: ["Character CNN", "a neural network that reads the link character by character"],
  app: ["PhishGuard", "all three together, plus the list of popular sites"],
};
const appRow = (k) => EV.splits[k].models.find((m) => m.name === "app");
const inTen = (r) => `${Math.round(r * 10)} in 10`;
const inHundred = (r) => `${Math.round(r * 100)} in 100`;

function renderAnswers() {
  const a = appRow("test"), x = appRow("external");
  const answer = (k, v, d, id) => el("div", { class: "card tile answer" }, el("div", { class: "k", text: k }),
    el("div", { class: "v", text: v, id }), el("div", { class: "d", text: d }));
  $("#answers").replaceChildren(
    answer("Phishing links caught", `about ${inTen(a.metrics.recall)}`,
      `On a completely different dataset: about ${inTen(x.metrics.recall)}.`),
    answer("Safe links wrongly flagged", `about ${inHundred(a.metrics.fpr)}`,
      `On a completely different dataset: about ${inHundred(x.metrics.fpr)}.`),
    answer("Time to check a link", "–", "typical time on this server", "answer-speed"));
  if (live) updateSpeed();
}

function waffle(title, parts) {
  const cells = [];
  parts.forEach((p) => { for (let i = 0; i < p.n; i++) cells.push(el("i", { style: { background: p.color } })); });
  return el("div", { class: "hundred" },
    el("h3", { class: "mini-title", text: title }),
    el("div", { class: "waffle", role: "img", "aria-label": `${title}: ${parts.map((p) => `${p.n} ${p.label}`).join(", ")}` }, ...cells),
    el("ul", { class: "waffle-key" }, ...parts.map((p) => el("li", {},
      el("i", { class: "sw", style: { background: p.color } }), el("b", { text: String(p.n) }), ` ${p.label}`))));
}

function renderHundred() {
  const m = appRow(simpleSplit).metrics, s = EV.splits[simpleSplit];
  const caught = Math.round(m.recall * 100), flagged = Math.round(m.fpr * 100);
  $("#hundred-sub").textContent = simpleSplit === "test"
    ? `Based on ${num(s.rows)} test links from websites the models never saw while learning.`
    : `Based on ${num(s.rows)} links collected by other people for a different project. This is harder: `
      + "many look unlike anything the models learned from.";
  $("#hundred").replaceChildren(
    waffle("100 phishing links", [{ n: caught, label: "caught", color: "var(--good)" },
      { n: 100 - caught, label: "missed (shown as safe)", color: "var(--crit)" }]),
    waffle("100 safe links", [{ n: 100 - flagged, label: "correctly passed", color: "var(--good)" },
      { n: flagged, label: "wrongly flagged as phishing", color: "var(--warn)" }]));
}

function renderCombo() {
  const rows = EV.splits[simpleSplit].models.filter((m) => PLAIN[m.name]);
  const singles = rows.filter((m) => m.kind === "model"), app = rows.find((m) => m.name === "app");
  const best = singles.reduce((a, b) => (b.metrics.accuracy > a.metrics.accuracy ? b : a));
  $("#combo-sub").textContent = app.metrics.accuracy > best.metrics.accuracy
    ? `Each model looks at a link in its own way, so they make different mistakes. Together they're right `
      + `${pct(app.metrics.accuracy, 1)} of the time, more than the best single model (${pct(best.metrics.accuracy, 1)}).`
    : `Together they're right ${pct(app.metrics.accuracy, 1)} of the time; the best single model `
      + `${pct(best.metrics.accuracy, 1)}.`;
  $("#combo").replaceChildren(...rows.map((m) => {
    const [name, what] = PLAIN[m.name], v = m.metrics.accuracy;
    return el("div", { class: `combo-row${m.name === "app" ? " app" : ""}` },
      el("div", { class: "combo-name" }, el("b", { text: name }), el("small", { text: what })),
      el("div", { class: "combo-track" }, el("i", { style: { width: pct(v, 2) } })),
      el("div", { class: "combo-val", text: pct(v, 1) }));
  }));
  $("#combo").append(el("p", { class: "note", text: "Share of links each one gets right." }));
}

function renderSimple() {
  if (!EV) return;
  renderAnswers(); renderHundred(); renderCombo();
}

/* =============================================================== live */
let live = null;

function updateSpeed() {
  const main = live.stages.analyze_total || live.stages.prediction, node = $("#answer-speed");
  if (node) node.textContent = main ? `${fmtMs(main.p50)} ms` : "–";
}

function tile(k, v, d) {
  return el("div", { class: "card tile" }, el("div", { class: "k", text: k }), el("div", { class: "v", text: v }),
    el("div", { class: "d", text: d }));
}

function renderLive(m) {
  live = m;
  const working = m.model_status.filter((x) => x.voting && x.loaded).length;
  const voters = m.model_status.filter((x) => x.voting).length;
  const n = (m.requests["/api/analyze"] || 0) + (m.requests["/predict"] || 0);
  const typical = (m.stages.analyze_total || m.stages.prediction)?.p50;
  $("#live-summary").textContent = `This server has checked ${num(n)} link${n === 1 ? "" : "s"} since it started`
    + (typical != null ? ` · a check takes about ${fmtMs(typical)} ms` : "") + ` · ${working} of ${voters} models working`;
  updateSpeed();
  const analysed = (m.requests["/api/analyze"] || 0) + (m.requests["/predict"] || 0);
  const main = m.stages.analyze_total || m.stages.prediction;
  $("#live-tiles").replaceChildren(
    tile("Links analysed", num(analysed), "since the server started"),
    tile("Median analysis time", main ? `${fmtMs(main.p50)} ms` : "–",
      main ? `95% of requests within ${fmtMs(main.p95)} ms` : "no requests yet"),
    tile("DNS lookups", num(m.requests["/api/dns"] || 0), "not counting cached ones"),
    tile("Uptime", uptime(m.uptime_s), `timings use the last ${m.window} runs per stage`));
  if ($("#tech").open) drawLatency();
  drawVerdicts();
  drawModelStatus();
}

function drawLatency() {
  const box = $("#latency");
  const rows = STAGES.filter(([k]) => live.stages[k]).map(([k, label, sub]) => ({ k, label, sub, ...live.stages[k] }));
  if (!rows.length) {
    box.replaceChildren(el("p", { class: "note" }, "No requests yet. ",
      el("a", { href: "/", text: "Analyse a link" }), " and the timings appear here within 5 seconds."));
    return;
  }
  const chart = svg("svg", { class: "chart", role: "img", "aria-label": "Time per stage" });
  box.replaceChildren(chart);
  const W = widthOf(box, 460), narrow = W < 420, labelW = narrow ? 112 : 150, valueW = narrow ? 70 : 92;
  const rowH = 34, barH = 10, T = 4, B = 18, H = T + rows.length * rowH + B;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const max = Math.max(...rows.map((r) => r.p95)) || 1, plotW = W - labelW - valueW;
  const x = (v) => labelW + plotW * Math.min(1, v / max);
  rows.forEach((r, i) => {
    const y = T + i * rowH + 6;
    chart.append(svg("text", { class: "ink", x: 0, y: y + 8, "font-size": 12, text: r.label }));
    if (!narrow) chart.append(svg("text", { x: 0, y: y + 21, "font-size": 10.5, text: r.sub }));
    chart.append(svg("path", { d: roundedRight(labelW, y, Math.max(2, x(r.p50) - labelW), barH, 4), fill: "var(--s1)" }));
    chart.append(svg("line", { x1: x(r.p95), x2: x(r.p95), y1: y - 3, y2: y + barH + 3, stroke: "var(--text)", "stroke-width": 2 }));
    chart.append(svg("text", { class: "strong", x: W - valueW + 8, y: y + 9, "font-size": 11.5, text: `${fmtMs(r.p50)} · ${fmtMs(r.p95)}` }));
    const hit = svg("rect", { class: "hit", x: 0, y: T + i * rowH, width: W, height: rowH });
    hover(hit, r.label, () => [["var(--s1)", "median", `${fmtMs(r.p50)} ms`], ["var(--text)", "95th percentile", `${fmtMs(r.p95)} ms`],
      [null, "slowest", `${fmtMs(r.max)} ms`], [null, "runs measured", num(r.n)]]);
    chart.append(hit);
  });
  chart.append(svg("line", { class: "baseline", x1: labelW, x2: labelW, y1: 0, y2: H - B }));
  chart.append(svg("text", { x: labelW, y: H - 3, "font-size": 10.5, text: "bar = median, tick = 95th percentile (ms)" }));
}

function drawVerdicts() {
  const v = live.verdicts, total = Object.values(v).reduce((a, b) => a + b, 0);
  if (!total) { $("#verdicts").replaceChildren(el("p", { class: "note", text: "None yet." })); return; }
  $("#verdicts").replaceChildren(...["safe", "suspicious", "phishing"].map((k) => {
    const n = v[k] || 0, st = VERDICT_STYLE[k];
    return el("div", { class: "vbar" },
      el("span", { class: "vbar-label" }, verdictIcon(k, 16), el("span", { text: st.label })),
      el("span", { class: "vbar-track" }, el("i", { style: { width: `${(100 * n) / total}%`, background: st.color } })),
      el("b", { text: `${num(n)} (${pct(n / total)})` }));
  }));
}

function drawModelStatus() {
  $("#model-status").replaceChildren(el("ul", { class: "mstatus" }, ...live.model_status.map((m) =>
    el("li", {}, el("i", { class: `dot ${m.loaded ? "ok" : "off"}`, "aria-hidden": "true" }),
      el("span", { text: m.label.split(" (")[0] }),
      el("small", { text: m.loaded ? (m.voting ? "loaded, votes" : "loaded, shown only") : "not loaded" })))));
}

async function refreshLive() {
  const status = $("#live-status");
  try {
    const r = await fetch("/api/metrics", { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    renderLive(await r.json());
    status.className = "live-dot on";
    status.textContent = `live · updated ${new Date().toLocaleTimeString()}`;
  } catch {
    status.className = "live-dot off";
    status.textContent = "can't reach the server";
  }
}

/* ========================================================= evaluation */
let split = "test", zoom = 1;

function splitSub() {
  const s = EV.splits[split], src = EV.source;
  $("#split-sub").textContent = split === "test"
    ? `${num(s.rows)} links on domains that never appear in training (${pct(s.phishing / s.rows, 1)} phishing).`
    : `${num(s.rows)} links from a different dataset (${pct(s.phishing / s.rows, 1)} phishing); `
      + `${pct(src.external_rows_on_train_domains / s.rows)} of them are on domains that also occur in training.`;
}

function drawROC() {
  const chart = $("#roc"), models = EV.splits[split].models;
  const W = widthOf(chart, 460), L = 46, R = 12, T = 10, B = 40;
  const plot = Math.min(W - L - R, 420), H = T + plot + B;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  chart.replaceChildren();
  const inRange = (pts) => pts.filter(([f]) => f <= zoom + 1e-9);
  const yMin = zoom < 1 ? Math.floor(Math.min(...models.map((m) => inRange(m.roc)[0][1])) * 10) / 10 : 0;
  const x = (f) => L + ((W - L - R) * f) / zoom;
  const y = (t) => T + plot * (1 - (t - yMin) / (1 - yMin));
  const ticks = (lo, hi) => [0, 0.25, 0.5, 0.75, 1].map((k) => lo + (hi - lo) * k);
  for (const t of ticks(0, zoom)) {
    chart.append(svg("line", { class: t ? "gridline" : "baseline", x1: x(t), x2: x(t), y1: T, y2: T + plot }));
    chart.append(svg("text", { x: x(t), y: T + plot + 16, "text-anchor": "middle", text: pct(t, zoom < 1 ? 1 : 0) }));
  }
  for (const t of ticks(yMin, 1)) {
    chart.append(svg("line", { class: t === yMin ? "baseline" : "gridline", x1: L, x2: W - R, y1: y(t), y2: y(t) }));
    chart.append(svg("text", { x: L - 6, y: y(t) + 4, "text-anchor": "end", text: pct(t) }));
  }
  chart.append(svg("text", { x: L + (W - L - R) / 2, y: H - 4, "text-anchor": "middle", text: "false-positive rate (legit links flagged)" }));
  chart.append(svg("text", { x: 12, y: T + plot / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${T + plot / 2})`, text: "recall (phishing caught)" }));
  if (zoom === 1) chart.append(svg("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "var(--axis)", "stroke-dasharray": "3 4" }));

  for (const m of models) {
    const pts = inRange(m.roc).map(([f, t]) => `${x(f).toFixed(1)},${y(Math.max(t, yMin)).toFixed(1)}`).join(" ");
    chart.append(svg("polyline", { points: pts, fill: "none", stroke: COLOR[m.name] || "var(--muted)",
      "stroke-width": m.kind === "model" ? 1.6 : 2.2, "stroke-dasharray": m.name === "app" ? "6 4" : null,
      "stroke-linejoin": "round" }));
  }
  for (const m of models) {
    if (m.metrics.fpr > zoom || m.metrics.recall < yMin) continue;
    chart.append(svg("circle", { cx: x(m.metrics.fpr), cy: y(m.metrics.recall), r: 5, fill: COLOR[m.name],
      stroke: "var(--surface)", "stroke-width": 2 }));
  }
  // crosshair: recall of every model at the hovered false-positive rate
  const cross = svg("line", { y1: T, y2: T + plot, stroke: "var(--muted)", "stroke-width": 1, visibility: "hidden" });
  const hit = svg("rect", { class: "hit", x: L, y: T, width: W - L - R, height: plot });
  chart.append(cross, hit);
  const grid = models[0].roc.map(([f]) => f);
  const at = (evt) => {
    const r = chart.getBoundingClientRect(), px = ((evt.clientX - r.left) / r.width) * W;
    const f = Math.max(0, Math.min(zoom, ((px - L) / (W - L - R)) * zoom));
    return grid.reduce((best, g, i) => (Math.abs(g - f) < Math.abs(grid[best] - f) ? i : best), 0);
  };
  hit.addEventListener("mousemove", (e) => {
    const i = at(e);
    cross.setAttribute("x1", x(grid[i])); cross.setAttribute("x2", x(grid[i])); cross.setAttribute("visibility", "visible");
    Tooltip.show(e, `false-positive rate ${pct(grid[i], 1)}`, models.map((m) => [COLOR[m.name], m.label, pct(m.roc[i][1], 1)]));
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); Tooltip.hide(); });

  $("#roc-legend").replaceChildren(...models.map((m) => el("span", {},
    el("i", { class: "sw", style: { background: COLOR[m.name] } }), `${m.label} · AUC ${f3(m.roc_auc)}`)));
}

function drawCMs() {
  $("#cms").replaceChildren(...EV.splits[split].models.map((m) => {
    const c = m.confusion, phish = c.tp + c.fn, legit = c.fp + c.tn;
    const cell = (n, of, good) => el("td", { class: good ? "ok" : "bad", style: { "--a": (0.12 + 0.6 * (n / of)).toFixed(2) } },
      el("b", { text: num(n) }), el("small", { text: pct(n / of, 1) }));
    return el("figure", { class: "cm" },
      el("figcaption", {}, el("i", { class: "sw", style: { background: COLOR[m.name] } }), m.label,
        el("small", { text: ` · threshold ${m.threshold}` })),
      el("table", {},
        el("thead", {}, el("tr", {}, el("th", { text: "" }), el("th", { text: "flagged" }), el("th", { text: "passed" }))),
        el("tbody", {},
          el("tr", {}, el("th", { text: "phishing" }), cell(c.tp, phish, true), cell(c.fn, phish, false)),
          el("tr", {}, el("th", { text: "legit" }), cell(c.fp, legit, false), cell(c.tn, legit, true)))));
  }));
}

function drawMetricsTable() {
  const cols = [["accuracy", "Accuracy"], ["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["fpr", "False-positive rate"]];
  const t = el("table", { class: "data" },
    el("thead", {}, el("tr", {}, el("th", { text: "Model" }), el("th", { text: "Threshold" }),
      ...cols.map(([, h]) => el("th", { text: h })), el("th", { text: "ROC-AUC" }))),
    el("tbody", {}, ...EV.splits[split].models.map((m) => el("tr", { class: m.name === "app" ? "strong" : "" },
      el("td", { text: m.label }), el("td", { text: String(m.threshold) }),
      ...cols.map(([k]) => el("td", { text: k === "f1" ? f3(m.metrics[k]) : pct(m.metrics[k], 1) })),
      el("td", { text: f3(m.roc_auc) })))));
  $("#metrics-table").replaceChildren(t);
}

/* -------------------------------------------------------- strategies */
const PANELS = [["val", "Validation (out-of-fold)", "used to choose"], ["test", "Internal test", "scored once"],
  ["external", "External dataset", "scored once"]];

function stratRows() {
  const rows = EV.strategies.filter((s) => s.val);           // the app's saved setting is soft_tuned itself
  return rows.map((s) => ({ ...s, isApp: s.key === EV.selection.baseline, isBest: s.key === EV.selection.val_best,
    isPick: s.key === EV.selection.recommended }));
}

function drawStrategies() {
  const box = $("#strategies"), rows = stratRows();
  const W = widthOf(box, 900), wide = W >= 760;
  const groups = wide ? [PANELS] : PANELS.map((p) => [p]);
  box.replaceChildren();
  for (const panels of groups) {
    const chart = svg("svg", { class: "chart", role: "img", "aria-label": `F1 by strategy: ${panels.map((p) => p[1]).join(", ")}` });
    box.append(chart);
    const labelW = wide ? 250 : Math.min(190, W * 0.48), gap = 22, rowH = 26, T = 34, B = 24;
    const panelW = (W - labelW - gap * (panels.length - 1)) / panels.length;
    const H = T + rows.length * rowH + B;
    chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
    rows.forEach((r, i) => {
      const y = T + i * rowH + rowH / 2;
      const label = wide || r.label.length < 30 ? r.label : `${r.label.slice(0, 28)}…`;
      chart.append(svg("text", { class: r.isApp ? "strong" : "ink", x: 0, y: y + 4, "font-size": 12, text: label }));
      if (r.isApp) chart.append(svg("text", { x: 0, y: y + 16, "font-size": 10, fill: "var(--s1)", text: "← the app (kept)" }));
    });
    panels.forEach(([k, title, sub], j) => {
      const x0 = labelW + j * (panelW + gap);
      const vals = rows.flatMap((r) => (r[k] ? [r[k].f1_ci?.[0] ?? r[k].f1, r[k].f1_ci?.[1] ?? r[k].f1] : []));
      const lo = Math.floor((Math.min(...vals) - 0.005) * 100) / 100, hi = Math.ceil((Math.max(...vals) + 0.005) * 100) / 100;
      const x = (v) => x0 + 8 + ((panelW - 16) * (v - lo)) / (hi - lo);
      chart.append(svg("text", { class: "strong", x: x0 + 8, y: 12, "font-size": 12, text: title }));
      chart.append(svg("text", { x: x0 + 8, y: 26, "font-size": 10.5, text: sub }));
      const appRow = rows.find((r) => r.isApp);
      for (const t of [lo, (lo + hi) / 2, hi]) {
        chart.append(svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: T - 2, y2: H - B }));
        chart.append(svg("text", { x: x(t), y: H - 6, "text-anchor": "middle", "font-size": 10.5, text: t.toFixed(3) }));
      }
      if (appRow?.[k]) chart.append(svg("line", { x1: x(appRow[k].f1), x2: x(appRow[k].f1), y1: T - 2, y2: H - B,
        stroke: "var(--s1)", "stroke-dasharray": "3 3" }));
      rows.forEach((r, i) => {
        const m = r[k]; if (!m) return;
        const y = T + i * rowH + rowH / 2, color = r.isApp ? "var(--s1)" : "var(--text)";
        if (m.f1_ci) chart.append(svg("line", { x1: x(m.f1_ci[0]), x2: x(m.f1_ci[1]), y1: y, y2: y, stroke: "var(--muted)", "stroke-width": 2 }));
        chart.append(svg("circle", { cx: x(m.f1), cy: y, r: 4.5, fill: color, stroke: "var(--surface)", "stroke-width": 2 }));
        const hit = svg("rect", { class: "hit", x: x0, y: y - rowH / 2, width: panelW, height: rowH });
        hover(hit, `${r.label} · ${title}`, () => [[color, "F1", f3(m.f1)],
          [null, "95% interval", m.f1_ci ? `${f3(m.f1_ci[0])} – ${f3(m.f1_ci[1])}` : "–"],
          [null, "precision", pct(m.precision, 1)], [null, "recall", pct(m.recall, 1)], [null, "false-positive rate", pct(m.fpr, 1)]]);
        chart.append(hit);
      });
    });
  }
  $("#strat-legend").replaceChildren(
    el("span", {}, el("i", { class: "sw", style: { background: "var(--s1)" } }), "the app's setting"),
    el("span", {}, el("i", { class: "sw", style: { background: "var(--text)" } }), "other strategies"),
    el("span", {}, el("i", { style: { width: "16px", height: "2px", background: "var(--muted)" } }), "95% interval"));
  const sel = EV.selection;
  $("#strat-rule").textContent = `${sel.rule} Result: best on validation ${sel.val_best}; within the tie margin: `
    + `${sel.tied_with_best.length} strategies; chosen: ${sel.recommended}, which is what the app already uses.`;
}

/* --------------------------------------------------------- allowlist */
function drawAllowlist() {
  const box = $("#allowlist");
  box.replaceChildren(...["test", "external"].filter((k) => EV.allowlist.effect[k]).map((k) => {
    const e = EV.allowlist.effect[k], o = EV.allowlist.overlap[k];
    const row = (label, m) => el("tr", {}, el("td", { text: label }), el("td", { text: f3(m.f1) }),
      el("td", { text: pct(m.precision, 1) }), el("td", { text: pct(m.recall, 1) }), el("td", { text: pct(m.fpr, 1) }));
    const parts = [
      el("h3", { class: "mini-title", text: k === "test" ? "Internal test" : "External dataset" }),
      el("div", { class: "allow-stats" },
        el("div", {}, el("b", { text: num(e.false_positives_removed) }), el("span", { text: "false alarms removed" })),
        el("div", {}, el("b", { text: num(e.phishing_hidden) }), el("span", { text: "caught phishing links passed as safe" })),
        el("div", {}, el("b", { text: pct(o.allowlisted_share, 1) }), el("span", { text: "of links are on allowlisted domains" }))),
      el("table", { class: "data" },
        el("thead", {}, el("tr", {}, ...["", "F1", "Precision", "Recall", "False-positive rate"].map((h) => el("th", { text: h })))),
        el("tbody", {}, row("Models alone", e.before), row("With the allowlist", e.after),
          ...(o.by_source.tranco ? [row("Models alone, without Tranco links", e.excl_tranco_before),
            row("With the allowlist, without Tranco links", e.excl_tranco_after)] : []))),
    ];
    if (o.by_source.tranco) parts.push(el("p", { class: "note", text:
      `The ${num(o.by_source.tranco.rows)} Tranco links in this set come from the same ranking as the allowlist, so `
      + "the allowlist can't be wrong on them. Leaving them out barely changes the result, so its gain is real." }));
    return el("div", {}, ...parts);
  }));
}

function drawEvaluation() {
  if (!EV) return;
  splitSub(); drawROC(); drawCMs(); drawMetricsTable(); drawStrategies(); drawAllowlist();
}

/* ------------------------------------------------------------ wiring */
function pressed(groupSel, btn) { $$(`${groupSel} button`).forEach((b) => b.setAttribute("aria-pressed", String(b === btn))); }
$$("#split button").forEach((b) => b.addEventListener("click", () => {
  simpleSplit = b.dataset.split; pressed("#split", b); renderHundred(); renderCombo();
}));
$$("#split-tech button").forEach((b) => b.addEventListener("click", () => {
  split = b.dataset.split; pressed("#split-tech", b); splitSub(); drawROC(); drawCMs(); drawMetricsTable();
}));
$$("#zoom button").forEach((b) => b.addEventListener("click", () => { zoom = Number(b.dataset.zoom); pressed("#zoom", b); drawROC(); }));

// The technical charts are drawn when that section is opened: closed, it has no width to draw at.
$("#tech").addEventListener("toggle", () => { if ($("#tech").open) { drawEvaluation(); if (live) drawLatency(); } });
renderSimple();
refreshLive();
setInterval(() => { if (!document.hidden) refreshLive(); }, 5000);
let lastW = innerWidth, resizeTimer;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (innerWidth === lastW) return;
    lastW = innerWidth;
    if ($("#tech").open) { drawEvaluation(); if (live) drawLatency(); }
  }, 150);
});
