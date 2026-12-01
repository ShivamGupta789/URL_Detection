/* Analysis page: one link through all six stages.
   Every number drawn here comes from the server's response (/api/analyze, /api/dns);
   nothing is simulated except the DNS steps explicitly tagged "illustration". */
"use strict";

const APP = pageData();
const THRESHOLD = APP.threshold;
const form = $("#form"), input = $("#url"), submit = $("#submit"), errorBox = $("#error");

// Contribution colours: one diverging pair, used for every "why" chart on the page.
const TOWARD = { phish: [231, 102, 36], legit: [51, 140, 237] };    // --s2 / --s1
const rgba = ([r, g, b], a) => `rgba(${r},${g},${b},${a})`;

const MODEL_HELP = {
  logreg_char: { reads: "character n-grams", text: "Reads the link as overlapping short character chunks and weighs each one." },
  lightgbm: { reads: `${APP.n_features} URL features`, text: `Gradient-boosted trees on ${APP.n_features} measured features: lengths, digits, brand words, TLD, ...` },
  random_forest: { reads: `${APP.n_features} URL features`, text: `A forest of decision trees on the same ${APP.n_features} features as LightGBM.` },
  char_cnn: { reads: "character sequence", text: "A neural network that reads the raw characters, one position at a time." },
};
const shortName = (m) => m.label.split(" (")[0];
const ms = (v) => (v == null ? "–" : v < 10 ? `${v.toFixed(1)} ms` : `${Math.round(v)} ms`);
const signed = (v, d = 2) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}`;

let current = null;            // last /api/analyze response
let selectedModel = null;

/* ================================================================ helpers */
function methodTag(method) {
  const exact = method === "exact";
  return el("span", { class: `method-tag ${exact ? "exact" : "approx"}`, text: exact ? "exact" : "approximate",
    title: exact ? "Computed exactly from the model: the parts add up to its score."
      : "Measured by re-running the model; the parts don't add up to its score." });
}

/* Characters coloured by how much they pushed the score (orange = towards phishing, blue = legit). */
function heatText(text, values) {
  const max = Math.max(1e-9, ...values.map(Math.abs));
  const box = el("div", { class: "heat", "aria-label": `“${text}” coloured by influence` });
  [...text].forEach((ch, i) => {
    const v = values[i] || 0;
    const a = Math.min(1, Math.abs(v) / max) * 0.85;
    const span = el("span", { text: ch, style: { background: rgba(v >= 0 ? TOWARD.phish : TOWARD.legit, a.toFixed(3)) } });
    hover(span, `“${ch}” (position ${i + 1})`, [[null, v >= 0 ? "towards phishing" : "towards legit", signed(v, 3)]]);
    box.append(span);
  });
  return box;
}

/* Diverging bars around zero. rows: [{label, sub, value}] */
function divBars(rows, unit = "log-odds") {
  const max = Math.max(1e-9, ...rows.map((r) => Math.abs(r.value)));
  return el("div", { class: "divbars" }, ...rows.map((r) => {
    const w = `${(Math.abs(r.value) / max) * 50}%`;
    const bar = el("div", { class: "db-track" },
      el("i", { class: "db-zero" }),
      el("span", { class: `db-bar ${r.value >= 0 ? "pos" : "neg"}`,
        style: r.value >= 0 ? { left: "50%", width: w } : { right: "50%", width: w } }));
    const row = el("div", { class: "db-row" },
      el("div", { class: "db-label" }, el("span", { text: r.label }), r.sub ? el("small", { text: r.sub }) : null),
      bar, el("div", { class: "db-val", text: signed(r.value) }));
    hover(row, r.label, [[rgba(r.value >= 0 ? TOWARD.phish : TOWARD.legit, 1), r.value >= 0 ? "towards phishing" : "towards legit",
      `${signed(r.value, 3)} ${unit}`], r.sub ? [null, r.sub, null] : null].filter(Boolean));
    return row;
  }));
}

const towardLegend = () => el("div", { class: "legend small" },
  el("span", {}, el("i", { class: "sw", style: { background: rgba(TOWARD.phish, 1) } }), "pushes towards phishing"),
  el("span", {}, el("i", { class: "sw", style: { background: rgba(TOWARD.legit, 1) } }), "pushes towards legit"));

const stat = (k, v) => el("div", { class: "stat" }, el("span", { text: k }), el("b", { text: v }));

/* ========================================================= stage 3 features */
// The loaded models that read the hand-made features (Random Forest only when its file is present).
const featureModels = (d) => d.models.filter((m) => MODEL_HELP[m.name]?.reads.endsWith("URL features") && m.status !== "unavailable")
  .map(shortName).join(", ");

function renderFeatures(d) {
  const ex = d.explanations || {};
  const lr = ex.logreg_char, lg = ex.lightgbm, cnn = ex.char_cnn;

  const p1 = $("#panel-ngrams");
  p1.replaceChildren();
  if (lr?.status === "ok") {
    const sample = [...new Set(Array.from({ length: Math.max(0, lr.input.length - 2) }, (_, i) => lr.input.slice(i, i + 3)))].slice(0, 12);
    p1.append(
      el("div", { class: "stats" }, stat("model", "Logistic Regression"), stat("n-grams", `${lr.ngrams_total}`),
        stat("distinct", `${lr.ngrams_distinct}`), stat("sizes", `${lr.ngram_range[0]} to ${lr.ngram_range[1]} characters`),
        stat("vector", `${lr.hashed_columns.toLocaleString("en-US")} hashed columns, TF-IDF`)),
      el("p", { class: "panel-lead", text: `The link is lower-cased and the scheme and “www.” are removed, then every chunk of ${lr.ngram_range[0]} to ${lr.ngram_range[1]} characters becomes one column:` }),
      el("div", { class: "mono-line", text: lr.input }),
      el("div", { class: "gram-row" }, ...sample.map((g) => el("code", { class: "gram", text: g })),
        el("span", { class: "more", text: `… ${lr.ngrams_total - sample.length} more` })));
  } else p1.append(unavailable("Logistic Regression"));

  const p2 = $("#panel-features");
  p2.replaceChildren();
  if (lg?.status === "ok") {
    const fmt = (f) => (f.binary ? (f.value ? "yes" : "no") : Number.isInteger(f.value) ? String(f.value) : f.value.toFixed(2));
    p2.append(
      el("div", { class: "stats" }, stat("models", featureModels(d)), stat("features", String(lg.n_features)),
        stat("order", "most influential first (LightGBM)")),
      el("div", { class: "feature-grid" }, ...lg.features.map((f) => {
        const cell = el("div", { class: `fcell${f.binary && f.value ? " on" : ""}` },
          el("span", { text: f.label }), el("b", { text: fmt(f) }));
        hover(cell, f.label, [[null, "value", fmt(f)], [null, "feature name", f.name], [null, "LightGBM contribution", signed(f.contribution, 3)]]);
        return cell;
      })));
  } else p2.append(unavailable("LightGBM"));

  const p3 = $("#panel-chars");
  p3.replaceChildren();
  if (cnn?.status === "ok") {
    const tiles = el("div", { class: "char-tiles" });
    cnn.ids_preview.forEach((id, i) => tiles.append(el("div", { class: `ctile${id === 1 ? " unk" : ""}` },
      el("span", { text: cnn.input[i] }), el("small", { text: String(id) }))));
    if (cnn.length > cnn.ids_preview.length) tiles.append(el("div", { class: "ctile more", text: `+${cnn.length - cnn.ids_preview.length}` }));
    if (cnn.max_len > cnn.length) tiles.append(el("div", { class: "ctile pad" }, el("span", { text: "0 × " + (cnn.max_len - cnn.length) }), el("small", { text: "padding" })));
    p3.append(
      el("div", { class: "stats" }, stat("model", "Character CNN"), stat("slots used", `${cnn.length} of ${cnn.max_len}`),
        stat("unknown characters", String(cnn.unknown_chars)), stat("cut off", cnn.truncated ? "yes, after 200 characters" : "no")),
      el("p", { class: "panel-lead", text: "Each character becomes a number (its position in the model's alphabet; 1 = unknown, 0 = padding) and the sequence is padded to a fixed length:" }),
      tiles);
  } else p3.append(unavailable("Character CNN"));
}

const unavailable = (name) => el("p", { class: "empty", text: `${name} isn't available right now, so its input can't be shown.` });

function setupTabs() {
  const tabs = $$('[role="tab"]');
  const select = (t) => tabs.forEach((x) => {
    const on = x === t;
    x.setAttribute("aria-selected", String(on));
    x.tabIndex = on ? 0 : -1;
    $(`#${x.getAttribute("aria-controls")}`).hidden = !on;
  });
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(t));
    t.addEventListener("keydown", (e) => {
      const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!d) return;
      const next = tabs[(i + d + tabs.length) % tabs.length];
      select(next);
      next.focus();
    });
  });
}

/* =========================================================== stage 4 models */
function renderModels(d) {
  const box = $("#models");
  box.replaceChildren(el("div", { class: "mt-head", "aria-hidden": "true" },
    el("span", { text: "Model" }), el("span", { text: "Prediction" }), el("span", { text: "P(phishing)" }),
    el("span", { text: "Time" }), el("span", { text: "Status" })));
  for (const m of d.models) {
    const ok = m.status === "ok";
    const leans = ok ? (m.probability >= 0.5 ? "phishing" : "legit") : null;
    const row = el("div", { class: `mt-row${ok ? "" : " failed"}`, role: "option", tabindex: 0, "data-model": m.name,
      "aria-selected": "false", "aria-label": `${shortName(m)}: ${ok ? `${pct(m.probability)} phishing` : m.status}` },
      el("div", { class: "mt-name" }, el("b", { text: shortName(m) }),
        el("small", { text: (MODEL_HELP[m.name]?.reads || "") + (m.voting ? "" : " · shown only, doesn't vote") })),
      el("div", {}, leans ? el("span", { class: `lean ${leans}`, text: leans === "phishing" ? "Phishing" : "Legit" }) : el("span", { class: "lean none", text: "–" })),
      el("div", { class: "mt-bar" },
        el("div", { class: "track-h" },
          ok ? el("div", { class: "fill", style: { width: pct(Math.max(m.probability, 0.004), 2) } }) : null,
          el("div", { class: "thr-line", style: { left: "50%" } })),
        el("span", { text: ok ? pct(m.probability, 1) : "–" })),
      el("div", { class: "mt-time", text: ms(m.ms) }),
      el("div", {}, el("span", { class: `status ${m.status}`, text: m.status === "ok" ? "ok" : m.status === "error" ? "failed" : "offline" })));
    hover(row, m.label, [[null, MODEL_HELP[m.name]?.text || "", null], ok ? [null, "dashed line = this model's own cut-off (50%)", null]
      : [null, m.error || "No answer.", null]]);
    const pick = () => selectModel(m.name);
    row.addEventListener("click", pick);
    row.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    box.append(row);
  }
  const first = d.models.find((m) => m.status === "ok" && d.explanations?.[m.name]) || d.models[0];
  selectModel(first.name);
}

function selectModel(name) {
  selectedModel = name;
  $$("#models .mt-row").forEach((r) => r.setAttribute("aria-selected", String(r.dataset.model === name)));
  const m = current.models.find((x) => x.name === name);
  const e = current.explanations?.[name];
  const why = $("#why");
  why.replaceChildren();
  const head = el("div", { class: "why-head" }, el("h3", { text: `Why ${shortName(m)} scored it ${m.probability != null ? pct(m.probability, 1) : "–"}` }));
  why.append(head);
  if (m.status !== "ok") { why.append(el("p", { class: "empty", text: m.error || "This model didn't answer." })); return; }
  if (!e) { why.append(el("p", { class: "empty", text: "No explanation is available for this model." })); return; }
  if (e.status !== "ok") { why.append(el("p", { class: "empty", text: e.error })); return; }
  head.append(methodTag(e.method));
  why.append(el("p", { class: "note", style: { marginTop: "2px" }, text: e.method_text }));

  if (name === "logreg_char") {
    why.append(heatText(e.input, e.chars), towardLegend(),
      el("div", { class: "grid grid-2 why-cols" },
        el("div", {}, el("h4", { text: "Chunks that pushed towards phishing" }),
          e.top_phishing.length ? divBars(e.top_phishing.map((r) => ({ label: `“${r.ngram}”`, sub: r.count > 1 ? `×${r.count}` : "", value: r.contribution })))
            : el("p", { class: "empty", text: "None." })),
        el("div", {}, el("h4", { text: "Chunks that pushed towards legit" }),
          e.top_legit.length ? divBars(e.top_legit.map((r) => ({ label: `“${r.ngram}”`, sub: r.count > 1 ? `×${r.count}` : "", value: r.contribution })))
            : el("p", { class: "empty", text: "None." }))),
      el("p", { class: "formula", text: `intercept ${signed(e.intercept)} + all ${e.ngrams_distinct} chunk terms = ${signed(e.logit)} log-odds → ${pct(e.probability, 1)}` }));
  } else if (name === "lightgbm") {
    const fmt = (f) => (f.binary ? (f.value ? "yes" : "no") : Number.isInteger(f.value) ? String(f.value) : f.value.toFixed(2));
    const rows = (n) => e.features.slice(0, n).map((f) => ({ label: f.label, sub: `= ${fmt(f)}`, value: f.contribution }));
    const holder = el("div", {}, divBars(rows(10)));
    const toggle = el("button", { class: "linkish", type: "button", text: `Show all ${e.n_features} features` });
    toggle.addEventListener("click", () => {
      const all = toggle.dataset.all !== "1";
      toggle.dataset.all = all ? "1" : "0";
      holder.replaceChildren(divBars(rows(all ? e.n_features : 10)));
      toggle.textContent = all ? "Show the top 10" : `Show all ${e.n_features} features`;
    });
    why.append(towardLegend(), holder, toggle,
      el("p", { class: "formula", text: `base value ${signed(e.base)} + ${e.n_features} feature contributions = ${signed(e.logit)} log-odds → ${pct(e.probability, 1)}` }));
  } else if (name === "char_cnn") {
    why.append(heatText(e.input, e.chars), towardLegend(),
      el("h4", { text: "Characters that mattered most when hidden" }),
      divBars(e.top.map((t) => ({ label: `“${t.char}”`, sub: `position ${t.index + 1}`, value: t.delta }))),
      el("p", { class: "formula", text: `model output ${signed(e.logit)} log-odds → ${pct(e.probability, 1)}.` +
        (e.truncated ? " Only the first 200 characters are read." : "") }));
  }
}

/* ====================================================== stage 5 aggregation */
function renderAggregation(d) {
  const agg = d.aggregation;
  const box = $("#agg-chart");
  const W = Math.max(300, box.getBoundingClientRect().width || 600);
  const narrow = W < 480;
  const L = narrow ? 96 : 150, R = 16, rowH = 34, top = 30;
  const voting = d.models.filter((m) => m.voting);
  const others = d.models.filter((m) => !m.voting && m.status === "ok");
  const rows = [...voting, ...others, { name: "avg", label: "Average (ensemble score)", probability: agg.score, status: "ok", avg: true }];
  const H = top + rows.length * rowH + 28;
  const x = (p) => L + p * (W - L - R);
  const s = svg("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
    "aria-label": `Model scores and their average ${pct(agg.score, 1)} against the threshold ${pct(THRESHOLD)}` });
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    s.append(svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: top - 6, y2: H - 22 }),
      svg("text", { x: x(t), y: H - 6, "text-anchor": t === 0 ? "start" : t === 1 ? "end" : "middle", text: pct(t) }));
  }
  s.append(svg("line", { x1: x(THRESHOLD), x2: x(THRESHOLD), y1: top - 12, y2: H - 22, stroke: "var(--text)", "stroke-width": 2, "stroke-dasharray": "5 4" }),
    svg("text", { class: "ink", x: x(THRESHOLD), y: top - 16, "text-anchor": "middle", text: `threshold ${pct(THRESHOLD)}` }));
  rows.forEach((m, i) => {
    const y = top + i * rowH + rowH / 2;
    const g = svg("g", {});
    if (m.avg) g.append(svg("line", { class: "baseline", x1: 0, x2: W, y1: y - rowH / 2, y2: y - rowH / 2 }));
    g.append(svg("text", { class: m.avg ? "strong" : "ink", x: 0, y: y + 4, text: narrow ? (m.avg ? "Average" : shortName(m).replace("Logistic Regression", "LogReg")) : (m.avg ? "Average" : shortName(m)) }));
    if (m.status !== "ok") {
      g.append(svg("text", { x: L, y: y + 4, text: m.status === "error" ? "failed: not counted" : "offline: not counted" }));
    } else {
      const cx = x(m.probability);
      g.append(svg("line", { x1: x(0), x2: x(1), y1: y, y2: y, stroke: "var(--grid)", "stroke-width": 2 }));
      if (m.avg) {
        g.append(svg("path", { d: `M${cx},${y - 9} L${cx + 9},${y} L${cx},${y + 9} L${cx - 9},${y} Z`, fill: "var(--text)", stroke: "var(--surface)", "stroke-width": 2 }));
      } else {
        g.append(svg("circle", { cx, cy: y, r: 7, fill: m.voting ? "var(--s1)" : "var(--surface)", stroke: m.voting ? "var(--surface)" : "var(--s1)", "stroke-width": 2 }));
      }
      g.append(svg("rect", { class: "hit", x: 0, y: y - rowH / 2, width: W, height: rowH }));
      hover(g, m.avg ? "Average of the voting models" : m.label, [[m.avg ? "var(--text)" : "var(--s1)", "P(phishing)", pct(m.probability, 1)],
        [null, m.avg ? "the ensemble score" : m.voting ? "counted in the average" : "shown only, not counted", null]]);
    }
    s.append(g);
  });
  box.replaceChildren(s);
  $("#agg-legend").replaceChildren(
    el("span", {}, el("i", { class: "sw", style: { background: "var(--s1)", borderRadius: "50%" } }), "a model's P(phishing)"),
    el("span", {}, el("i", { class: "sw", style: { background: "var(--text)", transform: "rotate(45deg)" } }), "average"),
    el("span", {}, el("i", { style: { width: 0, height: "12px", borderLeft: "2px dashed var(--text)" } }), "phishing threshold"));

  // explanation
  const ex = $("#agg-explain");
  ex.replaceChildren();
  const a = agg.agreement;
  const dots = el("div", { class: "agree-dots", "aria-hidden": "true" });
  for (let i = 0; i < a.total; i++) dots.append(el("i", { class: i < a.phishing ? "p" : "l" }));
  ex.append(el("div", { class: "agree" }, dots,
    el("div", {}, el("b", { text: `${a.phishing} of ${a.total} models lean phishing` }),
      el("small", { text: a.unanimous ? "They agree." : "They disagree, which is why their scores are averaged." }))));
  const used = d.models.filter((m) => agg.models_used.includes(m.name));
  ex.append(el("ol", { class: "agg-steps" },
    el("li", {}, "Average the voting models: ",
      el("code", { text: `(${used.map((m) => m.probability.toFixed(3)).join(" + ")}) ÷ ${used.length} = ${agg.score.toFixed(3)}` })),
    el("li", {}, "Compare with the threshold: ",
      el("code", { text: `${agg.score.toFixed(3)} ${agg.score >= THRESHOLD ? "≥" : "<"} ${THRESHOLD}` }),
      agg.score >= THRESHOLD ? " → above: phishing." : " → below: not phishing by score."),
    agg.allowlist_override ? el("li", {}, el("b", { text: "Allowlist: " }), `${d.domain} is one of the ~10,000 most visited domains, so the final score is set to 0.`) : null,
    agg.rule_override ? el("li", {}, el("b", { text: "Look-alike rule: " }), "the domain imitates a known brand, which flags it even though the score is below the threshold.") : null,
    !agg.allowlist_override && !agg.rule_override && d.verdict === "suspicious"
      ? el("li", {}, el("b", { text: "Warning sign: " }), "a strong warning sign was found, so the result is “Be careful” instead of “Safe”.") : null,
    el("li", {}, "Verdict: ", el("span", { class: `tagv ${d.verdict}` }, verdictIcon(d.verdict, 14), VERDICT_STYLE[d.verdict].label))));
  ex.append(el("p", { class: "note", text: `Method: ${agg.description} The agreement count is shown for information; it doesn't decide the verdict.` }));
  if (agg.degraded) {
    ex.append(el("p", { class: "note warn-text", text: `${agg.models_failed.length} model(s) didn't answer, so this average uses ${agg.models_used.length}. The threshold was tuned for all ${agg.models_used.length + agg.models_failed.length}, so treat this result with extra care.` }));
  }
}

/* ========================================================== stage 6 report */
const G = { cx: 120, cy: 120, r: 92, w: 16 };
const arcPoint = (p, r = G.r) => {
  const a = Math.PI * (1 - p);
  return [G.cx + r * Math.cos(a), G.cy - r * Math.sin(a)];
};
const arcPath = (p0, p1, r = G.r) => {
  const [x0, y0] = arcPoint(p0, r), [x1, y1] = arcPoint(p1, r);
  return `M${x0},${y0} A${r},${r} 0 0 1 ${x1},${y1}`;
};

function drawGauge(p, verdict) {
  const g = $("#gauge");
  [...g.children].forEach((c) => c.tagName !== "title" && c.remove());
  g.append(
    svg("path", { d: arcPath(0, THRESHOLD, G.r + 14), stroke: "var(--good)", "stroke-width": 3, fill: "none", opacity: 0.8 }),
    svg("path", { d: arcPath(THRESHOLD, 1, G.r + 14), stroke: "var(--crit)", "stroke-width": 3, fill: "none", opacity: 0.8 }),
    svg("path", { class: "track", d: arcPath(0, 1), "stroke-width": G.w, fill: "none", "stroke-linecap": "round" }));
  const len = Math.PI * G.r;
  g.append(svg("path", { class: "value", d: arcPath(0, 1), "stroke-width": G.w, fill: "none", "stroke-linecap": "round",
    stroke: VERDICT_STYLE[verdict].color, "stroke-dasharray": len, "stroke-dashoffset": len * (1 - Math.max(p, 0.005)), style: `--len:${len}` }));
  const [tx0, ty0] = arcPoint(THRESHOLD, G.r - G.w / 2 - 6), [tx1, ty1] = arcPoint(THRESHOLD, G.r + 20);
  g.append(svg("line", { x1: tx0, y1: ty0, x2: tx1, y2: ty1, stroke: "var(--muted)", "stroke-width": 2, "stroke-dasharray": "3 3" }));
  const [lx, ly] = arcPoint(THRESHOLD, G.r + 30);
  g.append(svg("text", { x: lx, y: ly, "text-anchor": "middle", text: `${Math.round(THRESHOLD * 100)}%` }),
    svg("text", { x: G.cx - G.r, y: G.cy + 20, "text-anchor": "middle", text: "0" }),
    svg("text", { x: G.cx + G.r, y: G.cy + 20, "text-anchor": "middle", text: "100" }));
  const num = svg("text", { class: "big", x: G.cx, y: G.cy - 8, "text-anchor": "middle", text: "0%" });
  g.append(num, svg("text", { class: "unit", x: G.cx, y: G.cy + 14, "text-anchor": "middle", text: "ensemble score" }));
  $("#gauge-title").textContent = `Ensemble score ${pct(p)}, threshold ${pct(THRESHOLD)}`;
  if (REDUCED) { num.textContent = pct(p); return; }
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / 900);
    num.textContent = pct(p * (1 - Math.pow(1 - t, 3)));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

const ACTIONS = {
  phishing: [
    "Don't open it, and don't enter passwords, card numbers or one-time codes on it.",
    "If you reached a real company through it, go to their site by typing the address yourself.",
    "If you already entered a password there: change it now (and anywhere you reuse it) and turn on two-factor sign-in.",
    "Report the message it came in as phishing to your email or messaging provider.",
  ],
  suspicious: [
    "Don't sign in from this link. Type the official address yourself instead.",
    "Check the real domain shown in the anatomy below: is it really the company you expect?",
    "If someone sent it unexpectedly, confirm with them through another channel.",
  ],
  safe: [
    "No phishing signs were found, but still check the address bar before entering a password.",
    "Be wary of pages that ask for more than the site normally would (codes, card details, ID).",
  ],
};

function renderReport(d) {
  const agg = d.aggregation;
  $("#risk-sub").textContent = d.allowlisted
    ? "Well-known domain: the allowlist sets the score to 0%."
    : `Average of ${agg.models_used.length} models. Flagged as malicious from ${pct(THRESHOLD)}.`;
  drawGauge(d.probability, d.verdict);

  const facts = $("#facts");
  facts.replaceChildren();
  const add = (k, ...v) => facts.append(el("dt", { text: k }), el("dd", {}, ...v));
  add("Classification", el("span", { class: `tagv ${d.verdict}` }, verdictIcon(d.verdict, 14), VERDICT_STYLE[d.verdict].label));
  add("Ensemble score", `${pct(d.probability, 1)}`, el("small", { text: d.allowlisted ? ` (models: ${pct(d.model_probability, 1)}, allowlisted)` : ` (threshold ${pct(THRESHOLD)})` }));
  add("Model agreement", `${agg.agreement.phishing} of ${agg.agreement.total} lean phishing`);
  add("Models used", `${agg.models_used.length}`, agg.models_failed.length ? el("small", { text: ` (${agg.models_failed.length} failed)` }) : null);
  add("Decided by", agg.allowlist_override ? "allowlist (well-known domain)" : agg.rule_override ? "look-alike rule"
    : d.verdict === "suspicious" ? "a strong warning sign" : "the models' average score");
  add("Domain", el("code", { text: d.domain }));
  add("Analysed as", el("code", { text: d.checked }));
  if (current.timing) add("Server time", `${ms(current.timing.prediction_ms)} prediction, ${ms(current.timing.explanations_ms)} explanations`);

  renderAnatomy($("#anatomy"), d.parts);
  $("#real-domain").replaceChildren(realDomainNote(d.parts));

  const reasons = $("#reasons");
  reasons.replaceChildren();
  const list = d.reasons.length ? d.reasons : [{ level: "info", text: "No obvious warning signs in the link itself." }];
  for (const r of list) {
    const lvl = { high: "high", medium: "medium", info: "info" }[r.level] || "info";
    reasons.append(el("li", {}, el("span", { class: `lvl ${lvl}`, text: lvl === "high" ? "danger" : lvl === "medium" ? "caution" : "info" }),
      el("span", { text: r.text })));
  }
  $("#actions").replaceChildren(...ACTIONS[d.verdict].map((t) => el("li", { text: t })));
}

/* =============================================================== summary */
// The clean card under the verdict: the real website, the main reasons and what to do.
const RANK = { high: 0, medium: 1, info: 2 };
const hostTyped = (url) => url.trim().replace(/^[a-z][a-z0-9+.-]*:\/\//i, "").split(/[/?#]/)[0].split("@").pop().split(":")[0];

function renderQuick(d) {
  const box = $("#quick-domain");
  box.replaceChildren(realDomainNote(d.parts));
  const typed = hostTyped(d.url);
  if (/[A-Z]/.test(typed)) {
    box.firstChild.append(` Capital letters don't change a web address: ${typed} is the same as ${typed.toLowerCase()}.`);
  }
  const top = [...d.reasons].sort((a, b) => (RANK[a.level] ?? 2) - (RANK[b.level] ?? 2)).slice(0, 3);
  const list = top.length ? top : [{ level: "info", text: "No obvious warning signs in the link itself." }];
  $("#quick-reasons").replaceChildren(...list.map((r) => {
    const lvl = RANK[r.level] !== undefined ? r.level : "info";
    return el("li", {}, el("span", { class: `lvl ${lvl}`, text: lvl === "high" ? "danger" : lvl === "medium" ? "caution" : "info" }),
      el("span", { text: r.text }));
  }));
  $("#quick-actions").replaceChildren(...ACTIONS[d.verdict].slice(0, 2).map((t) => el("li", { text: t })));
}

/* =============================================================== verdict */
function renderVerdict(d) {
  const v = VERDICT_STYLE[d.verdict];
  $("#verdict").className = `verdict ${d.verdict}`;
  $("#v-badge").replaceChildren(verdictIcon(d.verdict));
  $("#v-title").textContent = v.label;
  $("#v-text").textContent = d.allowlisted
    ? `${d.domain} is one of the most visited websites, so it's treated as safe.`
    : d.aggregation.rule_override
      ? "It imitates a well-known brand, even though the models' score is low. Don't log in here."
      : d.verdict === "phishing"
        ? "Don't enter passwords or payment details on this site."
        : d.verdict === "suspicious"
          ? "The models score it low, but it has a strong warning sign. Double-check the address."
          : "No signs of phishing were found.";
  $("#v-url").textContent = d.url;
}

/* ============================================================ stage rail */
function rail(d) {
  const agg = d.aggregation;
  $("#m-input").textContent = d.domain;
  const lr = d.explanations?.logreg_char, lg = d.explanations?.lightgbm;
  $("#m-features").textContent = [lg?.status === "ok" ? `${lg.n_features} features` : null,
    lr?.status === "ok" ? `${lr.ngrams_total} n-grams` : null].filter(Boolean).join(" · ") || "–";
  const okCount = d.models.filter((m) => m.voting && m.status === "ok").length;
  $("#m-models").textContent = `${okCount}/${d.models.filter((m) => m.voting).length} ok · ${ms(d.timing?.models_ms)}`;
  $("#m-agg").textContent = `${agg.agreement.phishing} of ${agg.agreement.total} lean phishing`;
  $("#m-report").textContent = VERDICT_STYLE[d.verdict].label;
  $(".stage-rail").dataset.verdict = d.verdict;
}

let spy = null;
function scrollSpy() {
  spy?.disconnect();
  const links = Object.fromEntries($$(".stage-rail a").map((a) => [a.getAttribute("href").slice(1), a]));
  spy = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) {
      Object.values(links).forEach((a) => a.removeAttribute("aria-current"));
      links[e.target.id]?.setAttribute("aria-current", "step");
    }
  }, { rootMargin: "-45% 0px -50% 0px" });
  Object.keys(links).forEach((id) => $(`#${id}`) && spy.observe($(`#${id}`)));
}

/* ================================================================ DNS stage */
let dnsWatch = null, dnsPending = null;
function startDNS() {
  if (!dnsPending) return;
  const url = dnsPending;
  dnsPending = null;
  runDNS(url);
}
async function runDNS(url) {
  dnsWatch?.disconnect();
  $("#d-url").value = url;
  $("#m-dns").textContent = "looking up…";
  $("#d-steps").replaceChildren();
  try {
    const r = await prepare();
    const tr = r.trace || {};
    $("#m-dns").textContent = tr.ok ? `${tr.hops.length} live hops${r.cached ? " (cached)" : ""}`
      : r.found ? "address found" : "no address";
    // Play the animation once, when the stage comes into view.
    dnsWatch = new IntersectionObserver((es) => {
      if (es.some((e) => e.isIntersecting)) { dnsWatch.disconnect(); play(); }
    }, { threshold: 0.35 });
    dnsWatch.observe($("#st-dns"));
  } catch (err) {
    $("#m-dns").textContent = /IP address/.test(err.message) ? "not needed (IP)" : "unavailable";
    $("#d-error").textContent = err.message;
  }
}

/* ================================================================= flow */
function validate(url) {
  if (!url.trim()) return "Please paste a link first.";
  if (/\s/.test(url.trim())) return "A link can't contain spaces.";
  return "";
}

async function analyse(url) {
  errorBox.textContent = "";
  const problem = validate(url);
  if (problem) { errorBox.textContent = problem; input.setAttribute("aria-invalid", "true"); input.focus(); return; }
  input.removeAttribute("aria-invalid");
  submit.disabled = true;
  submit.replaceChildren(el("span", { class: "spinner" }), "Analysing");
  try {
    const d = await postJSON("/api/analyze", { url });
    current = d;
    $("#result").hidden = false;
    $("#result").classList.remove("in");
    void $("#result").offsetWidth;                     // restart the entrance animation
    $("#result").classList.add("in");
    renderVerdict(d);
    renderQuick(d);
    rail(d);
    renderFeatures(d);
    renderModels(d);
    if (report.open) renderAggregation(d);    // drawn at its real width, so only when visible
    renderReport(d);
    scrollSpy();
    Recent.add(d);
    drawRecent();
    $("#verdict").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" });
    dnsPending = d.checked;                    // looked up only if the detailed report is opened
    if (report.open) startDNS();
  } catch (err) {
    errorBox.textContent = err.message;
    input.setAttribute("aria-invalid", "true");
  } finally {
    submit.disabled = false;
    submit.textContent = "Analyse";
  }
}

/* ========================================================== recent checks */
function drawRecent() {
  const box = $("#recent");
  const list = Recent.load();
  box.replaceChildren();
  $("#recent-clear").hidden = !list.length;
  if (!list.length) {
    box.append(el("p", { class: "empty", text: "Links you analyse will appear here, so you can compare their scores." }));
    return;
  }
  box.append(el("div", { class: "recent-row recent-axis", "aria-hidden": "true", style: { cursor: "default", paddingBottom: "2px" } },
    el("span"),
    el("div", { style: { position: "relative", height: "16px" } },
      ...[0, THRESHOLD, 1].map((t) => el("span", {
        style: { position: "absolute", left: pct(t), transform: `translateX(${t === 0 ? "0" : t === 1 ? "-100%" : "-50%"})`,
          fontSize: "0.72rem", color: "var(--faint)", whiteSpace: "nowrap" },
        text: t === THRESHOLD ? `threshold ${pct(t)}` : pct(t) }))),
    el("span")));
  for (const r of list) {
    const v = VERDICT_STYLE[r.verdict];
    const row = el("div", { class: "recent-row", role: "button", tabindex: 0 },
      el("span", { class: "u", text: r.url }),
      el("div", { class: "dot-track" },
        el("span", { class: "thr", style: { left: pct(THRESHOLD, 1) } }),
        el("span", { class: "dot", style: { left: pct(r.p, 1), background: v.color } })),
      el("span", { class: `tagv ${r.verdict}` }, verdictIcon(r.verdict, 14), v.label));
    hover(row, r.url, [[v.color, v.label, pct(r.p, 1)], [null, r.rule ? "flagged by the look-alike rule" : "click to analyse again", null]]);
    const again = () => { input.value = r.url; analyse(r.url); };
    row.addEventListener("click", again);
    row.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); again(); } });
    box.append(row);
  }
}

/* ================================================================= events */
form.addEventListener("submit", (e) => { e.preventDefault(); analyse(input.value); });
$$("#examples .chip").forEach((c) => c.addEventListener("click", () => { input.value = c.dataset.url; analyse(c.dataset.url); }));
$("#again").addEventListener("click", () => {
  $("#result").hidden = true;
  input.value = "";
  window.scrollTo({ top: 0, behavior: REDUCED ? "auto" : "smooth" });
  input.focus();
});
$("#recent-clear").addEventListener("click", () => { Recent.clear(); drawRecent(); });
let resizeTimer;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => current && report.open && renderAggregation(current), 150);
});
// The detailed report is closed by default; its chart is drawn when it opens.
const report = $("#report");
report.addEventListener("toggle", () => { if (report.open && current) { renderAggregation(current); startDNS(); } });
$("#open-report").addEventListener("click", () => {
  report.open = true;
  report.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" });
});
setupTabs();

const preset = new URLSearchParams(location.search).get("url");
// A shared link (?url=...): show recent checks only once the result is in, so the result doesn't push them down.
if (preset) {
  input.value = preset;
  $("#recent-card").hidden = true;
  analyse(preset).finally(() => { $("#recent-card").hidden = false; });
}
drawRecent();
