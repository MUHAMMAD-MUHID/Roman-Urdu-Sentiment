const byId = (id) => document.getElementById(id);
const modelNames = {
  lexicon: "Extended lexicon",
  spark: "Spark MLlib TF-IDF",
  spark_silver: "Spark MLlib + silver data",
  transformer: "Multilingual XLM-R",
  transformer_ft: "XLM-R fine-tuned (UCI)",
  transformer_ft_silver: "XLM-R fine-tuned (UCI + silver)",
  transformer_ft_large: "XLM-R large fine-tuned (silver, then UCI)",
  finetuned: "XLM-R fine-tuned on GPU",
};
const modelOrder = ["lexicon", "spark", "spark_silver", "transformer", "transformer_ft", "transformer_ft_silver", "transformer_ft_large"];
// The engines a visitor can call, and the benchmark model that scores each of them.
const engineOrder = ["lexicon", "spark", "transformer", "finetuned"];
const engines = {
  lexicon: {
    label: "Rules", name: "Extended lexicon", bench: "lexicon",
    what: "A word list with rules for negation and intensifiers. Every decision can be traced to a word.",
    fit: "Quick triage and fully explainable results.",
  },
  spark: {
    label: "Spark ML", name: "Spark MLlib TF-IDF", bench: "spark_silver",
    what: "A classifier trained with Apache Spark on the UCI corpus and a larger silver-label corpus, then served without Spark.",
    fit: "Lightweight servers with no GPU and no model download.",
  },
  transformer: {
    label: "XLM-R", name: "Multilingual XLM-R", bench: "transformer",
    what: "A multilingual language model used as published, with no training on our data.",
    fit: "A baseline, and text unlike anything in our training data.",
  },
  finetuned: {
    label: "XLM-R tuned", name: "XLM-R fine-tuned", bench: "transformer_ft",
    what: "XLM-R trained further on labeled Roman Urdu on a GPU, then compressed to 8-bit for CPU serving.",
    fit: "The highest accuracy available in this demo.",
  },
};
const labels = ["negative", "neutral", "positive"];
const formatNumber = new Intl.NumberFormat("en");
const formatTime = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "medium" });
const patternNames = {
  spelling_variant: "Spelling variants",
  code_switch: "Code-switching",
  negation: "Negation",
  contrast: "Contrast",
  implicit_sentiment: "Implicit sentiment",
  sarcasm: "Sarcasm",
  mixed_polarity: "Mixed polarity",
};
const views = {
  product: "Sentiment analysis for Roman Urdu and English",
  try: "Try it",
  api: "API reference",
  performance: "Performance",
  realtime: "Real-time",
};

function element(tag, text, className) {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = text;
  if (className) result.className = className;
  return result;
}

function message(target, text, state = "error") {
  target.hidden = !text;
  target.dataset.state = state;
  target.textContent = text || "";
}

async function request(path, data) {
  const response = await fetch(path, data ? {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  } : undefined);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || "The server could not complete the request.");
  }
  return response.json();
}

function badge(label) {
  return element("span", labels.includes(label) ? label : "—", `badge ${labels.includes(label) ? label : ""}`);
}

/* ---------- Views ---------- */

let kafkaTimer;
function currentView() {
  const id = location.hash.slice(1);
  return Object.hasOwn(views, id) ? id : "product";
}

function renderView() {
  const view = currentView();
  document.querySelectorAll(".view").forEach((section) => {
    section.hidden = section.id !== `view-${view}`;
  });
  document.querySelectorAll("[data-view]").forEach((link) => {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  document.title = view === "product" ? `Mizaj · ${views.product}` : `${views[view]} · Mizaj`;
  if (view === "realtime") startKafka();
}

window.addEventListener("hashchange", () => {
  renderView();
  window.scrollTo(0, 0);
});

function showDemo() {
  byId("demo-title").scrollIntoView({ block: "center" });
}

document.querySelectorAll("[data-jump]").forEach((link) => {
  link.addEventListener("click", (event) => {
    event.preventDefault();
    byId(link.dataset.jump).scrollIntoView();
  });
});
document.querySelectorAll("[data-scroll-demo]").forEach((link) => {
  link.addEventListener("click", (event) => {
    event.preventDefault();
    showDemo();
    byId("message").focus({ preventScroll: true });
  });
});

/* ---------- Tabs, copy buttons, base URL ---------- */

document.querySelectorAll("[data-tabs]").forEach((group) => {
  const tabs = [...group.querySelectorAll('[role="tab"]')];
  const select = (tab, focus) => {
    for (const other of tabs) {
      const active = other === tab;
      other.setAttribute("aria-selected", String(active));
      other.tabIndex = active ? 0 : -1;
      byId(other.getAttribute("aria-controls")).hidden = !active;
    }
    if (focus) tab.focus();
  };
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (step) {
        event.preventDefault();
        select(tabs[(index + step + tabs.length) % tabs.length], true);
      }
    });
  });
});

const base = location.origin;
byId("base-url").textContent = base;
document.querySelectorAll("[data-template]").forEach((code) => {
  code.textContent = code.textContent.replaceAll("{{base}}", base);
});

document.querySelectorAll("[data-copy]").forEach((button) => {
  button.addEventListener("click", async () => {
    const text = document.querySelector(button.dataset.copy).textContent;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Press Ctrl+C";
      const range = document.createRange();
      range.selectNodeContents(document.querySelector(button.dataset.copy));
      getSelection().removeAllRanges();
      getSelection().addRange(range);
    }
    setTimeout(() => { button.textContent = "Copy"; }, 1800);
  });
});

/* ---------- Engines available on this deployment ---------- */

let methods = ["lexicon"];
let selected = "lexicon";
const methodsReady = request("/api/methods").then((data) => {
  methods = data.methods;
  selected = ["finetuned", "spark", "lexicon"].find((name) => methods.includes(name)) || methods[0];
  setStatus(`${methods.length} ${methods.length === 1 ? "engine" : "engines"} online`, "online");
}).catch(() => {
  setStatus("Engines unavailable", "offline");
});

function setStatus(text, state) {
  byId("top-status").textContent = text;
  byId("engine-status").dataset.status = state;
}

methodsReady.then(() => {
  byId("engine-choice").append(...methods.map((method) => {
    const label = element("label", undefined, "engine");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "engine";
    input.value = method;
    input.checked = method === selected;
    input.addEventListener("change", () => {
      selected = method;
      showVerdict();
    });
    label.append(input, element("span", engines[method]?.label || method));
    return label;
  }));
  for (const [id, withAll] of [["bulk-engine", false], ["api-engine", true]]) {
    const select = byId(id);
    select.replaceChildren(...[...methods, ...(withAll ? ["all"] : [])].map((method) => new Option(method === "all" ? "all" : engines[method]?.label || method, method)));
    select.value = selected;
  }
  byId("engine-docs").replaceChildren(...[...methods.map((method) => [method, engines[method]?.name || method, engines[method]?.fit || ""]),
    ["all", "Every available engine", "Runs each engine and returns every label with its timing."]].map(([id, name, note]) => {
    const row = element("tr");
    const key = element("th");
    key.scope = "row";
    key.append(element("code", id));
    row.append(key, element("td", name), element("td", note));
    return row;
  }));
  renderEngineTable();
});

/* ---------- Live demo ---------- */

const textInput = byId("message");
function updateCount() {
  byId("character-count").textContent = `${textInput.value.length} / ${textInput.maxLength}`;
}
textInput.addEventListener("input", updateCount);
updateCount();

document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    textInput.value = button.dataset.example;
    updateCount();
    if (!button.closest(".console")) showDemo();
    analyze();
  });
});

let results = {};
let runId = 0;

function methodCard(method) {
  const card = element("article", undefined, "method-card");
  card.dataset.state = "loading";
  card.append(element("h3", engines[method]?.name || modelNames[method] || method), element("strong", "Analyzing", "method-label"), element("small", "", "method-time"));
  return card;
}

function fillCard(card, label, detail) {
  card.dataset.state = label ? "done" : "error";
  card.dataset.label = label || "";
  card.querySelector(".method-label").textContent = label || "No result";
  card.querySelector(".method-time").textContent = detail;
}

function renderAnnotated(reply) {
  const fixes = new Map(reply.edits.map((edit) => [edit.from, edit.to]));
  const target = byId("annotated");
  const parts = [];
  let marked = 0;
  for (const piece of reply.original.split(/(\s+)/)) {
    const core = piece.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
    const fix = core && fixes.get(core.toLowerCase().replace("’", "'"));
    if (!fix) {
      parts.push(piece);
      continue;
    }
    const start = piece.indexOf(core);
    const ruby = element("ruby");
    ruby.style.setProperty("--i", marked++);
    ruby.append(element("span", core, "base"), element("rt", fix));
    parts.push(piece.slice(0, start), ruby, piece.slice(start + core.length));
  }
  target.className = "annotated fresh";
  target.replaceChildren(...parts);
  byId("normalized").textContent = reply.normalized;
}

function showVerdict(failure) {
  const entry = results[selected];
  const result = byId("result");
  const verdict = byId("verdict");
  const name = engines[selected]?.label || selected;
  if (entry) {
    result.dataset.state = "done";
    verdict.dataset.label = entry.label;
    byId("verdict-label").textContent = entry.label;
    byId("verdict-meta").textContent = `${engines[selected]?.name || selected} · ${entry.ms} ms`;
  } else if (failure) {
    result.dataset.state = "error";
    verdict.dataset.label = "";
    byId("verdict-label").textContent = "No result";
    byId("verdict-meta").textContent = `${name}: ${failure}`;
  } else {
    result.dataset.state = "loading";
    verdict.dataset.label = "";
    byId("verdict-label").textContent = "Analyzing";
    byId("verdict-meta").textContent = `Waiting for ${name}`;
  }
}

function showAgreement(found) {
  const note = byId("agreement");
  note.hidden = found.length < 2;
  if (note.hidden) return;
  const same = new Set(found).size === 1;
  note.dataset.state = same ? "agree" : "disagree";
  note.textContent = same
    ? `All ${found.length} engines agree: ${found[0]}.`
    : `The engines disagree: ${[...new Set(found)].join(", ")}. Open the comparison below to see who said what.`;
}

async function analyze() {
  const current = ++runId;
  await methodsReady;
  results = {};
  const cards = methods.map(methodCard);
  byId("method-results").replaceChildren(...cards);
  byId("agreement").hidden = true;
  message(byId("analysis-error"));
  showVerdict();
  let annotated = false;
  const text = textInput.value;
  byId("annotated").className = "annotated";
  byId("annotated").textContent = text;
  const found = await Promise.all(methods.map(async (method, index) => {
    const started = performance.now();
    try {
      const reply = await request("/api/analyze", { text, model: method });
      if (current !== runId) return null;
      const ms = Math.round(performance.now() - started);
      results[method] = { label: reply.sentiment, ms };
      fillCard(cards[index], reply.sentiment, `${ms} ms`);
      if (!annotated) {
        annotated = true;
        renderAnnotated(reply);
      }
      if (method === selected) showVerdict();
      return reply.sentiment;
    } catch (error) {
      if (current === runId) {
        fillCard(cards[index], "", error.message);
        if (method === selected) showVerdict(error.message);
      }
      return null;
    }
  }));
  if (current === runId) showAgreement(found.filter(Boolean));
}

byId("analysis-form").addEventListener("submit", (event) => {
  event.preventDefault();
  analyze();
});
analyze();

/* ---------- Bulk analysis ---------- */

const BULK_LIMIT = 100;
const BULK_WORKERS = 3;
const sampleMessages = [
  "Delivery bht fast thi, service bhi achi thi!",
  "Picture quality achi nahi hai.",
  "Delivery Friday ko scheduled hai.",
  "Product ka quality bilkul bakwas hai, waste of money.",
  "Packaging bohat achi thi lekin product bilkul fake nikla.",
  "Mujhe ye phone bohat pasand aya, battery zabardast hai.",
  "Order abhi tak nahi aya, customer support bhi jawab nahi deta.",
  "Size theek hai, color picture jaisa hi hai.",
];

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let index = 0; index < text.length; index++) {
    const char = text[index];
    if (quoted) {
      if (char === '"' && text[index + 1] === '"') { cell += '"'; index++; }
      else if (char === '"') quoted = false;
      else cell += char;
    } else if (char === '"') quoted = true;
    else if (char === ",") { row.push(cell); cell = ""; }
    else if (char === "\n" || char === "\r") {
      if (char === "\r" && text[index + 1] === "\n") index++;
      row.push(cell);
      cell = "";
      rows.push(row);
      row = [];
    } else cell += char;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows.filter((items) => items.some((item) => item.trim()));
}

function messagesFromCsv(text) {
  const rows = parseCsv(text);
  const header = rows[0]?.map((name) => name.trim().toLowerCase()) ?? [];
  const named = header.findIndex((name) => ["text", "review", "reviews", "comment", "comments", "message", "messages"].includes(name));
  const column = Math.max(named, 0);
  return (named >= 0 ? rows.slice(1) : rows).map((items) => (items[column] ?? "").replace(/\s+/g, " ").trim());
}

byId("bulk-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const status = byId("bulk-status");
  if (file.size > 2_000_000) {
    status.textContent = "That file is over 2 MB. Split it and try again.";
    return;
  }
  const text = await file.text();
  const lines = /\.csv$/i.test(file.name) ? messagesFromCsv(text) : text.split(/\r?\n/);
  byId("bulk-text").value = lines.map((line) => line.trim()).filter(Boolean).join("\n");
  status.textContent = `Loaded ${formatNumber.format(lines.filter((line) => line.trim()).length)} messages from ${file.name}.`;
  event.target.value = "";
});
byId("bulk-sample").addEventListener("click", () => {
  byId("bulk-text").value = sampleMessages.join("\n");
});

let bulkRows = [];
let bulkStop = false;
let bulkEngine = "lexicon";

function bulkSummary() {
  const done = bulkRows.filter((row) => row.label);
  const counts = Object.fromEntries(["positive", "neutral", "negative"].map((name) => [name, done.filter((row) => row.label === name).length]));
  const box = byId("bulk-summary");
  box.hidden = !done.length;
  if (!done.length) return;
  const bar = element("div", undefined, "share-bar");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", Object.entries(counts).map(([name, count]) => `${count} ${name}`).join(", "));
  const legend = element("div", undefined, "share-legend");
  for (const [name, count] of Object.entries(counts)) {
    const segment = element("i", undefined, name);
    segment.style.width = `${(count / done.length) * 100}%`;
    bar.append(segment);
    const item = element("span");
    item.append(element("b", String(count)), element("small", `${name} · ${Math.round((count / done.length) * 100)}%`));
    legend.append(item);
  }
  box.replaceChildren(bar, legend);
}

function csvCell(value) {
  const safe = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value;
  return `"${safe.replaceAll('"', '""')}"`;
}

byId("bulk-download").addEventListener("click", () => {
  const lines = ["row,message,sentiment,engine", ...bulkRows.map((row, index) =>
    [index + 1, csvCell(row.text), row.label || "", bulkEngine].join(","))];
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(["﻿" + lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }));
  link.download = "mizaj-sentiment.csv";
  link.click();
  URL.revokeObjectURL(link.href);
});

byId("bulk-stop").addEventListener("click", () => { bulkStop = true; });

byId("bulk-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  await methodsReady;
  const all = byId("bulk-text").value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  const status = byId("bulk-status");
  if (!all.length) {
    status.textContent = "Add at least one message, or load the sample.";
    return;
  }
  bulkEngine = byId("bulk-engine").value;
  bulkRows = all.slice(0, BULK_LIMIT).map((text) => ({ text: text.slice(0, 800), label: "", error: "" }));
  bulkStop = false;
  const run = byId("bulk-run");
  const progress = byId("bulk-progress");
  run.disabled = true;
  byId("bulk-stop").hidden = false;
  byId("bulk-download").disabled = true;
  progress.hidden = false;
  progress.max = bulkRows.length;
  progress.value = 0;
  const body = byId("bulk-rows");
  const cells = bulkRows.map((row, index) => {
    const tr = element("tr");
    const cell = element("td", "…");
    tr.append(element("td", String(index + 1)), element("td", row.text), cell);
    return { tr, cell };
  });
  body.replaceChildren(...cells.map((item) => item.tr));
  byId("bulk-table").hidden = false;
  bulkSummary();
  let next = 0;
  let finished = 0;
  const trimmed = all.length > BULK_LIMIT ? ` Only the first ${BULK_LIMIT} of ${formatNumber.format(all.length)} messages are analyzed per run.` : "";
  const update = () => {
    status.textContent = `Analyzed ${finished} of ${bulkRows.length}.${trimmed}`;
    progress.value = finished;
    bulkSummary();
  };
  update();
  const worker = async () => {
    while (!bulkStop) {
      const index = next++;
      if (index >= bulkRows.length) return;
      try {
        const reply = await request("/api/analyze", { text: bulkRows[index].text, model: bulkEngine });
        bulkRows[index].label = reply.sentiment;
        cells[index].cell.replaceChildren(badge(reply.sentiment));
      } catch (error) {
        bulkRows[index].error = error.message;
        cells[index].cell.textContent = error.message;
        cells[index].tr.dataset.state = "error";
      }
      finished++;
      update();
    }
  };
  await Promise.all(Array.from({ length: BULK_WORKERS }, worker));
  const failed = bulkRows.filter((row) => row.error).length;
  status.textContent = `${bulkStop ? "Stopped after" : "Finished"} ${finished} of ${bulkRows.length} messages${failed ? `, ${failed} failed` : ""}.${trimmed}`;
  progress.hidden = true;
  run.disabled = false;
  byId("bulk-stop").hidden = true;
  byId("bulk-download").disabled = !bulkRows.some((row) => row.label);
});

/* ---------- Wording test ---------- */

const phraseCases = {
  negation: ["Picture quality achi hai.", "Picture quality achi nahi hai.", "nahi"],
  spelling: ["Delivery bht fast thi.", "Delivery bohat fast thi.", "bohat"],
};
const phraseCase = byId("phrase-case");
const phraseButton = byId("compare-phrases");

function showPhrases() {
  const [before, after, changed] = phraseCases[phraseCase.value];
  const start = after.indexOf(changed);
  byId("phrase-before").textContent = before;
  byId("phrase-after").replaceChildren(after.slice(0, start), element("mark", changed), after.slice(start + changed.length));
  byId("phrase-results").replaceChildren();
  byId("phrase-status").textContent = "";
}

phraseCase.addEventListener("change", showPhrases);
showPhrases();
phraseButton.addEventListener("click", async () => {
  const [before, after] = phraseCases[phraseCase.value];
  await methodsReady;
  phraseButton.disabled = phraseCase.disabled = true;
  byId("phrase-results").replaceChildren();
  byId("phrase-status").textContent = "Running every engine…";
  const rows = await Promise.all(methods.map(async (model) => {
    const row = element("tr");
    row.append(element("th", engines[model]?.name || model));
    const values = await Promise.allSettled([before, after].map((text) => request("/api/analyze", { model, text })));
    for (const value of values) {
      const cell = element("td");
      if (value.status === "fulfilled") cell.append(badge(value.value.sentiment));
      else cell.textContent = value.reason.message;
      row.append(cell);
    }
    return row;
  }));
  byId("phrase-results").replaceChildren(...rows);
  byId("phrase-status").textContent = "Test finished.";
  phraseButton.disabled = phraseCase.disabled = false;
});

/* ---------- API console ---------- */

byId("api-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  await methodsReady;
  const button = byId("api-send");
  const status = byId("api-status");
  button.disabled = true;
  status.textContent = "Sending…";
  const started = performance.now();
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: byId("api-text").value, model: byId("api-engine").value }),
    });
    const body = await response.json().catch(() => ({ error: "The reply was not JSON." }));
    status.textContent = `${response.status} ${response.statusText || (response.ok ? "OK" : "Error")} · ${Math.round(performance.now() - started)} ms`;
    byId("api-response").textContent = JSON.stringify(body, null, 2);
    byId("api-output").hidden = false;
  } catch {
    status.textContent = "The request did not reach the server. Check your connection and retry.";
  } finally {
    button.disabled = false;
  }
});

/* ---------- Benchmark data: product summary and Performance page ---------- */

let benchmarkData;
let currentSet = "uci";

function bar(metric, value, display) {
  const row = element("div", undefined, "bar-row");
  row.setAttribute("aria-label", `${metric} ${display}`);
  const track = element("div", undefined, "bar-track");
  const fill = element("span");
  fill.style.width = `${Math.max(0, Math.min(value * 100, 100))}%`;
  track.append(fill);
  row.append(track, element("strong", display));
  return row;
}

function statsFor(set) {
  return benchmarkData?.stats?.sets?.[set];
}

function rangeText(model, set = currentSet) {
  const found = statsFor(set)?.models?.[model];
  if (!found) return "";
  const { accuracy, macro_f1: f1 } = found;
  return `95% range: accuracy ${(accuracy.low * 100).toFixed(0)}–${(accuracy.high * 100).toFixed(0)}% · macro-F1 ${f1.low.toFixed(2)}–${f1.high.toFixed(2)}`;
}

function renderChart() {
  const overall = benchmarkData.report.sets[currentSet].overall;
  const models = Object.entries(overall);
  byId("benchmark-size").textContent = `${models[0][1].n} examples, balanced across the three classes${currentSet === "silver" ? ". Labels come from a second, AI-assisted source" : ""}`;
  byId("model-chart").replaceChildren(...models.map(([model, metrics]) => {
    const row = element("div", undefined, "chart-model");
    row.append(
      element("h3", modelNames[model]),
      bar("Accuracy", metrics.accuracy, `${(metrics.accuracy * 100).toFixed(1)}%`),
      bar("Macro-F1", metrics.macro_f1, metrics.macro_f1.toFixed(3)),
      element("small", rangeText(model), "range-note"),
    );
    return row;
  }));
  const selector = byId("matrix-model");
  const previous = selector.value;
  selector.replaceChildren(...models.map(([model]) => new Option(modelNames[model], model)));
  if (Object.hasOwn(overall, previous)) selector.value = previous;
  renderMatrix();
  renderPairs();
}

function errorModels() {
  const present = Object.keys(benchmarkData.report.sets.uci.overall);
  return modelOrder.filter((model) => present.includes(model));
}

function renderPairs() {
  const pairs = statsFor(currentSet)?.pairs;
  if (!pairs) {
    byId("pair-table").replaceChildren(element("p", "Run python -m sentiment stats to compute significance tests.", "empty"));
    return;
  }
  const table = element("table", undefined, "pair-table");
  const header = table.createTHead().insertRow();
  for (const text of ["Engine A", "Engine B", "Only A right", "Only B right", "p-value", "Verdict"]) {
    const cell = element("th", text);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const pair of pairs) {
    const row = body.insertRow();
    const real = pair.p < 0.05;
    const better = pair.first_only > pair.second_only ? pair.first : pair.second;
    [modelNames[pair.first], modelNames[pair.second], pair.first_only, pair.second_only,
      pair.p < 0.001 ? "<0.001" : pair.p.toFixed(3),
      real ? `${modelNames[better]} is better` : "Tied"].forEach((value, position) => {
      const cell = row.insertCell();
      cell.textContent = value;
      if (position === 5) cell.className = real ? "verdict-real" : "verdict-tied";
    });
  }
  byId("pair-table").replaceChildren(table);
}

function renderMatrix() {
  const matrix = benchmarkData.report.sets[currentSet].overall[byId("matrix-model").value].confusion;
  const table = element("table", undefined, "matrix");
  table.createCaption().textContent = "Reference labels by row and predictions by column";
  const header = table.createTHead().insertRow();
  for (const label of ["Reference", ...labels]) {
    const cell = element("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const actual of labels) {
    const row = body.insertRow();
    const label = element("th", actual);
    label.scope = "row";
    row.append(label);
    for (const predicted of labels) {
      const cell = row.insertCell();
      cell.textContent = matrix[actual][predicted];
      if (actual === predicted) cell.className = "matrix-match";
    }
  }
  byId("confusion-matrix").replaceChildren(table);
}
byId("matrix-model").addEventListener("change", renderMatrix);

function renderFindings() {
  const { report, stats } = benchmarkData;
  const titles = { uci: "300 held-out UCI comments", challenge: "30 authored mixed-language examples", silver: "1,500 held-out silver-label comments" };
  byId("findings").replaceChildren(...Object.keys(report.sets).map((set) => {
    const overall = report.sets[set].overall;
    const ranked = Object.entries(overall).sort((a, b) => b[1].accuracy - a[1].accuracy);
    const [bestModel, best] = ranked[0];
    const card = element("article", undefined, "finding");
    card.append(element("h3", titles[set] || set));
    card.append(element("p", `${modelNames[bestModel]} scored highest: ${(best.accuracy * 100).toFixed(1)}% accuracy, macro-F1 ${best.macro_f1.toFixed(2)}.`, "finding-main"));
    const pairs = stats?.sets?.[set]?.pairs;
    if (pairs) {
      const tied = ranked.slice(1).map(([model]) => model).filter((model) => {
        const pair = pairs.find((item) => [item.first, item.second].includes(model) && [item.first, item.second].includes(bestModel));
        return pair && pair.p >= 0.05;
      });
      card.append(element("p", tied.length
        ? `Not clearly better than: ${tied.map((model) => modelNames[model]).join(", ")}.`
        : "Clearly better than every other engine here.", "finding-note"));
      card.append(element("small", rangeText(bestModel, set), "range-note"));
    }
    return card;
  }));
}

function renderEngineTable() {
  const overall = benchmarkData?.report?.sets?.uci?.overall;
  const rows = engineOrder.map((method) => {
    const engine = engines[method];
    const row = element("tr");
    const name = element("th");
    name.scope = "row";
    name.append(engine.name);
    if (methods.length && !methods.includes(method)) name.append(element("small", "Not enabled on this deployment"));
    const score = element("td");
    const found = overall?.[engine.bench];
    if (found) {
      score.append(element("strong", `${(found.accuracy * 100).toFixed(0)}%`));
      const range = statsFor("uci")?.models?.[engine.bench]?.accuracy;
      if (range) score.append(element("small", `95% range ${(range.low * 100).toFixed(0)}–${(range.high * 100).toFixed(0)}%`));
    } else score.textContent = "—";
    row.append(name, element("td", engine.what), score, element("td", engine.fit));
    return row;
  });
  byId("engine-rows").replaceChildren(...rows);
}

function renderAccuracy() {
  const overall = benchmarkData.report.sets.uci.overall;
  const served = engineOrder.map((method) => ({ method, bench: engines[method].bench })).filter((item) => overall[item.bench]);
  if (!served.length) return;
  const top = served.reduce((best, item) => (overall[item.bench].accuracy > overall[best.bench].accuracy ? item : best));
  const metrics = overall[top.bench];
  const range = statsFor("uci")?.models?.[top.bench]?.accuracy;
  const percent = (value) => `${(value * 100).toFixed(0)}%`;
  let lead = `On ${metrics.n} held-out comments, ${engines[top.method].name} labels ${percent(metrics.accuracy)} correctly${range ? `, with a 95% range of ${percent(range.low)} to ${percent(range.high)}` : ""}.`;
  const strongest = Object.entries(overall).sort((a, b) => b[1].accuracy - a[1].accuracy)[0];
  if (!served.some((item) => item.bench === strongest[0])) {
    lead += ` A larger model in our benchmark, ${modelNames[strongest[0]]}, reaches ${percent(strongest[1].accuracy)} but is not served in this demo.`;
  }
  byId("accuracy-lead").textContent = lead;
  const matrix = metrics.confusion;
  const wrong = labels.reduce((sum, actual) => sum + labels.filter((predicted) => predicted !== actual).reduce((inner, predicted) => inner + matrix[actual][predicted], 0), 0);
  const flips = matrix.positive.negative + matrix.negative.positive;
  if (!wrong) return;
  const withNeutral = wrong - flips;
  const bar = byId("split-bar");
  const neutral = element("span", `${withNeutral} involve neutral`, "with-neutral");
  neutral.style.width = `${(withNeutral / wrong) * 100}%`;
  const swapped = element("span", String(flips), "flips");
  swapped.style.width = `${(flips / wrong) * 100}%`;
  bar.replaceChildren(neutral, swapped);
  bar.setAttribute("aria-label", `${withNeutral} of ${wrong} mistakes involve the neutral class and ${flips} swap positive and negative`);
  byId("split-caption").textContent = `${engines[top.method].name} made ${wrong} mistakes on ${metrics.n} comments. ${withNeutral} involved the neutral class. Only ${flips} swapped positive and negative, the red segment.`;
  byId("accuracy").hidden = false;
}

function renderProduct() {
  const { report } = benchmarkData;
  const cleaning = report.cleaning;
  const total = cleaning.retained_rows + (cleaning.silver?.retained_rows ?? 0);
  const tested = Object.values(report.sets).reduce((count, set) => count + Object.values(set.overall)[0].n, 0);
  const proof = byId("hero-proof");
  proof.textContent = `Trained on ${formatNumber.format(total)} cleaned comments and tested on ${formatNumber.format(tested)} it never saw. Every score is published with its error range.`;
  proof.hidden = false;
  renderEngineTable();
  renderAccuracy();
}

/* Larger models tried on more data (PyTorch scores from the GPU runs, not served). */
function renderScale() {
  const tuning = benchmarkData.report.finetuning;
  const later = tuning?.scale;
  if (!later) return;
  const earlier = tuning.improve?.runs?.large_staged?.test_before_quantization;
  const rows = [
    ...(earlier ? [{ name: "XLM-R large, UCI and silver data", scores: earlier }] : []),
    { name: "XLM-R large, adds Daraz reviews", scores: later.runs.xlmr_large?.test_before_quantization },
    { name: "MuRIL large, adds Daraz reviews", scores: later.runs.muril_large?.test_before_quantization },
    { name: "Both models averaged", scores: later.ensemble_test_before_quantization },
  ].filter((row) => row.scores);
  const sets = [["uci", "UCI"], ["silver", "Silver"], ["daraz", "Daraz reviews"], ["challenge", "Challenge"]]
    .filter(([set]) => rows.some((row) => row.scores[set]));
  if (!rows.length || !sets.length) return;
  const size = (set) => rows.find((row) => row.scores[set])?.scores[set].n;
  const head = [element("th", "Model")];
  head[0].scope = "col";
  for (const [set, title] of sets) {
    const cell = element("th", `${title} (${formatNumber.format(size(set))})`);
    cell.scope = "col";
    head.push(cell);
  }
  byId("scale-head").replaceChildren(...head);
  const best = Object.fromEntries(sets.map(([set]) => [set, Math.max(...rows.map((row) => row.scores[set]?.accuracy ?? 0))]));
  byId("scale-rows").replaceChildren(...rows.map((entry) => {
    const row = element("tr");
    const name = element("th", entry.name);
    name.scope = "row";
    row.append(name);
    for (const [set] of sets) {
      const score = entry.scores[set];
      const cell = row.insertCell();
      if (!score) {
        cell.textContent = "—";
        cell.setAttribute("aria-label", "Not measured");
        continue;
      }
      cell.textContent = `${(score.accuracy * 100).toFixed(1)}%`;
      if (score.accuracy === best[set]) cell.className = "best";
    }
    return row;
  }));
  const top = rows.reduce((leader, row) => ((row.scores.uci?.accuracy ?? 0) > (leader.scores.uci?.accuracy ?? 0) ? row : leader));
  const { accuracy, n } = top.scores.uci;
  const spread = Math.round(196 * Math.sqrt((accuracy * (1 - accuracy)) / n));
  byId("scale-lead").textContent = `Best on UCI: ${top.name}, ${(accuracy * 100).toFixed(1)}%. With ${n} comments the 95% range is about ±${spread} points, so a gap of a few points is not a clear win.`;
  byId("scale-note").textContent = "Accuracy measured before compression, on test comments held out from training. Each model was trained once. Daraz reviews are mostly English and code-mixed product reviews. These models are about 560 MB each and are not served in the demo. Best score in each column in green.";
  byId("scale-panel").hidden = false;
}

function annotatorNote(agreement) {
  return agreement.annotators === "ai"
    ? ". Labeled by two AI passes, not people, so agreement is likely higher than between humans"
    : "";
}

function renderErrors() {
  const filter = byId("error-tag");
  const examplesForSet = benchmarkData.examples.filter((row) => row.set === currentSet);
  const choices = new Set(examplesForSet.flatMap((row) => row.cause ? [row.cause] : row.tags.split("|").filter(Boolean)));
  const tag = choices.has(filter.value) ? filter.value : "all";
  filter.replaceChildren(new Option("All patterns", "all"), ...[...choices].sort().map((key) => new Option(patternNames[key] || key, key)));
  filter.value = tag;
  const examples = examplesForSet.filter((row) => tag === "all" || row.cause === tag || row.tags.split("|").includes(tag));
  byId("error-head").replaceChildren(...["Example", "Reference", ...errorModels().map((model) => modelNames[model]), "Review"]
    .map((name) => Object.assign(element("th", name), { scope: "col" })));
  const errors = examples.filter((row) => errorModels().some((model) => row[model] && row[model] !== row.label));
  const shown = tag === "all" ? errors : examples;
  byId("error-rows").replaceChildren(...shown.map((row) => {
    const tr = element("tr");
    tr.append(element("td", row.text));
    for (const [index, value] of [row.label, ...errorModels().map((model) => row[model])].entries()) {
      const cell = element("td");
      cell.append(badge(value));
      if (index && value && value !== row.label) {
        cell.dataset.mismatch = "true";
        cell.setAttribute("aria-label", `${value}, missed the reference label`);
      }
      tr.append(cell);
    }
    tr.append(element("td", row.note ? `${row.cause}. ${row.note}` : "—"));
    return tr;
  }));
  const scope = currentSet === "uci" ? "Reviewed UCI sample · " : "";
  byId("error-summary").textContent = examples.length
    ? `${scope}${errors.length} of ${examples.length} examples missed by at least one engine.`
    : "No cases available for this selection.";
}

document.querySelectorAll("[data-set]").forEach((button) => {
  button.addEventListener("click", () => {
    currentSet = button.dataset.set;
    document.querySelectorAll("[data-set]").forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
    renderChart();
    renderErrors();
  });
});
byId("error-tag").addEventListener("change", renderErrors);

async function loadBenchmarks() {
  try {
    benchmarkData = await request("/api/benchmark");
    const { report, agreement } = benchmarkData;
    const silver = report.cleaning.silver;
    const cleaning = report.cleaning;
    byId("cleaning").replaceChildren(...[
      ["Original UCI records", cleaning.source_rows],
      ["Duplicate rows removed", cleaning.duplicate_rows],
      ["Conflicting rows removed", cleaning.conflicting_rows],
      ["Invalid rows removed", cleaning.invalid_rows],
      ["UCI records retained", cleaning.retained_rows],
      ...(silver ? [
        ["Silver corpus records", silver.source_rows],
        ["Silver rows already in UCI", silver.shared_with_gold_rows],
        ["Silver conflicting rows removed", silver.conflicting_rows],
        ["Silver records retained", silver.retained_rows],
      ] : []),
    ].map(([label, value]) => {
      const row = element("div");
      row.append(element("dt", label), element("dd", formatNumber.format(value ?? 0)));
      return row;
    }));
    document.querySelector('[data-set="silver"]').hidden = !report.sets.silver;
    byId("agreement-status").textContent = agreement
      ? `Two annotators labeled ${agreement.items} items and agreed on ${agreement.percent_agreement}% (Cohen’s κ ${agreement.cohens_kappa ?? "undefined"})${annotatorNote(agreement)}.`
      : "75 items per reviewer. Percent agreement and Cohen’s kappa are pending two completed sheets.";
    renderChart();
    renderErrors();
    renderFindings();
    renderProduct();
    renderScale();
    byId("research-grid").hidden = false;
  } catch (error) {
    byId("accuracy-lead").textContent = "The benchmark report is not available on this deployment.";
    byId("findings").replaceChildren(element("p", "Results are not available yet.", "empty"));
    message(byId("benchmark-error"), `${error.message} Run python -m sentiment evaluate to generate the benchmark.`);
  }
}
loadBenchmarks();

/* ---------- Real-time ---------- */

const publishStatus = byId("publish-status");
const publishButton = byId("publish");
const kafkaStates = {
  connected: "Broker connected",
  connecting: "Checking broker connection",
  setup: "Broker connected. Create the project topics.",
  offline: "Broker offline. Start Kafka to publish messages.",
  unavailable: "Install the Kafka client from requirements.txt.",
  hosted: "Not connected on this deployment.",
};
let publishing = false;
let connected = false;
let pendingEvent;
let latestEventId;
let eventFingerprint = "";

function updatePublishButton() {
  publishButton.disabled = !connected || publishing || Boolean(pendingEvent);
  publishButton.textContent = publishing ? "Publishing…" : "Publish to Kafka";
}

function renderFeed(events) {
  const fingerprint = JSON.stringify([latestEventId, events.map(({ id, partition, offset }) => [id, partition, offset])]);
  if (fingerprint === eventFingerprint) return;
  eventFingerprint = fingerprint;
  byId("event-count").textContent = `${events.length} ${events.length === 1 ? "event" : "events"}`;
  byId("feed").replaceChildren(...(events.length ? events.map((item) => {
    const row = element("article", undefined, "feed-item");
    if (item.id === latestEventId) row.dataset.latest = "true";
    const detail = element("div");
    const time = item.time ? formatTime.format(new Date(item.time)) + " · " : "";
    detail.append(element("p", item.text), element("small", `${time}Partition ${item.partition} · Offset ${item.offset} · ${item.id}`));
    row.append(detail, badge(item.sentiment));
    if (item.predictions) {
      const votes = element("div", undefined, "feed-votes");
      for (const [method, label] of Object.entries(item.predictions)) {
        const vote = badge(label);
        vote.title = modelNames[method] || method;
        vote.textContent = `${engines[method]?.label || method}: ${label}`;
        votes.append(vote);
      }
      detail.append(votes);
    }
    return row;
  }) : [element("p", "Predictions appear here as the worker processes messages.", "empty")]));
}

function renderLake(summary) {
  const badgeText = byId("lake-badge");
  if (!summary) {
    badgeText.textContent = "Idle";
    byId("lake-status").textContent = "Start the job with python -m sentiment kafka stream to see throughput here.";
    byId("lake-stats").replaceChildren();
    byId("minute-bars").replaceChildren();
    byId("lake-methods").replaceChildren();
    return;
  }
  const last = summary.last_batch || {};
  const age = (Date.now() - new Date(summary.updated_at).getTime()) / 1000;
  badgeText.textContent = age < 30 ? "Running" : "Stopped";
  byId("lake-status").textContent = `${formatNumber.format(summary.batches)} micro-batches, updated ${formatTime.format(new Date(summary.updated_at))}`;
  const stats = [
    ["Events scored", formatNumber.format(summary.events)],
    ["Invalid messages", formatNumber.format(summary.invalid)],
    ["Last batch", last.events_per_second ? `${formatNumber.format(last.events_per_second)} events/s` : "—"],
    ["Latency, last batch", last.mean_latency_ms != null ? `${formatNumber.format(last.mean_latency_ms)} ms` : "—"],
  ];
  byId("lake-stats").replaceChildren(...stats.map(([label, value]) => {
    const item = element("div");
    item.append(element("strong", value), element("span", label));
    return item;
  }));
  const minutes = Object.entries(summary.per_minute || {}).slice(-30);
  const peak = Math.max(1, ...minutes.map(([, count]) => count));
  byId("minute-bars").replaceChildren(...minutes.map(([minute, count]) => {
    const bar = element("i");
    bar.style.height = `${Math.max(6, (count / peak) * 100)}%`;
    bar.title = `${count} events at ${new Date(minute).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
    return bar;
  }));
  byId("lake-methods").replaceChildren(...Object.entries(summary.by_method || {}).map(([method, counts]) => {
    const row = element("tr");
    row.append(element("th", engines[method]?.name || modelNames[method] || method));
    for (const label of ["positive", "neutral", "negative"]) row.append(element("td", formatNumber.format(counts[label] || 0)));
    return row;
  }));
}

function displayKafka(state) {
  connected = state.status === "connected";
  byId("stream-notice").hidden = state.status !== "hosted";
  const detail = kafkaStates[state.status] || kafkaStates.unavailable;
  byId("stream-connection").textContent = connected ? `${detail} · ${state.broker}` : detail;
  updatePublishButton();
  renderFeed(state.events);
  renderLake(state.summary);
  if (!pendingEvent) return;
  const result = state.events.find((event) => event.id === pendingEvent.id);
  if (result) {
    message(publishStatus, `Prediction received: ${result.sentiment}. Event ${result.id}`, "info");
    pendingEvent = undefined;
  } else if (Date.now() > pendingEvent.deadline) {
    message(publishStatus, "Message published. Start the sentiment worker if no prediction arrives.");
    pendingEvent = undefined;
  }
  updatePublishButton();
}

// Poll only while the Real-time page is open, and stop for good on a hosted deployment with no broker.
async function pollKafka() {
  kafkaTimer = undefined;
  if (currentView() !== "realtime") return;
  let hosted = false;
  try {
    const state = await request("/api/kafka");
    hosted = state.status === "hosted";
    displayKafka(state);
  } catch {
    displayKafka({ status: "offline", events: [] });
  }
  if (!hosted && currentView() === "realtime" && !kafkaTimer) kafkaTimer = setTimeout(pollKafka, 1800);
}

function startKafka() {
  if (!kafkaTimer) pollKafka();
}

byId("publish-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (publishing || pendingEvent || !connected) return;
  publishing = true;
  pendingEvent = undefined;
  updatePublishButton();
  message(publishStatus, "Sending text to Kafka…", "info");
  try {
    const result = await request("/api/kafka", { text: byId("stream-text").value });
    pendingEvent = { id: result.id, deadline: Date.now() + 20000 };
    latestEventId = result.id;
    message(publishStatus, `Published event ${result.id}. Waiting for the worker prediction…`, "info");
  } catch (error) {
    message(publishStatus, error.message);
  } finally {
    publishing = false;
    updatePublishButton();
  }
});

renderView();
