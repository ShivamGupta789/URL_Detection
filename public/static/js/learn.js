/* "How links work" page: URL anatomy explorer. The DNS animation is in dns.js. */
"use strict";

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
        el("h3", { text: info.name }),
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
        box.append(el("h3", { style: { margin: "20px 0 0", fontSize: "1rem" }, text: "Query parameters" }), table);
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

/* ----------------------------------------------------------------- start */
const preset = new URLSearchParams(location.search).get("url");
if (preset) {
  $("#a-url").value = preset;
  $("#d-url").value = preset;
}
breakDown($("#a-url").value);
if (preset && location.hash === "#dns") {
  prepare().then(play).catch((err) => { $("#d-error").textContent = err.message; });
}
