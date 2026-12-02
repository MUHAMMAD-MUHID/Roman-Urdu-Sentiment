const byId = (id) => document.getElementById(id);
const modelNames = {
  lexicon: "Extended lexicon",
  spark: "Spark MLlib TF-IDF",
  transformer: "Multilingual XLM-R",
};
const labels = ["negative", "neutral", "positive"];
const symbols = { positive: "+", negative: "−", neutral: "≈" };
const formatNumber = new Intl.NumberFormat("en");
const formatTime = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium", timeStyle: "medium",
});
const patternNames = {
  spelling_variant: "Spelling variants",
  code_switch: "Code-switching",
  negation: "Negation",
  contrast: "Contrast",
  implicit_sentiment: "Implicit sentiment",
  sarcasm: "Sarcasm",
  mixed_polarity: "Mixed polarity",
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
    throw new Error(body.error || "The local server could not complete the request.");
  }
  return response.json();
}

function renderView() {
  const id = location.hash.slice(1);
  const view = ["playground", "benchmarks", "stream"].includes(id) ? id : "playground";
  document.querySelectorAll(".view").forEach((section) => {
    section.hidden = section.id !== view;
  });
  document.querySelectorAll("[data-view]").forEach((link) => {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}

window.addEventListener("hashchange", () => {
  renderView();
  window.scrollTo(0, 0);
});
renderView();

const textInput = byId("message");
const analyzeButton = byId("analyze");
function updateCount() {
  byId("character-count").textContent = `${textInput.value.length} / ${textInput.maxLength}`;
}

textInput.addEventListener("input", updateCount);
updateCount();
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    textInput.value = button.dataset.example;
    updateCount();
    textInput.focus();
  });
});

function prediction(label, text) {
  const result = byId("result");
  result.dataset.label = label;
  result.querySelector(".prediction-symbol").textContent = symbols[label] || "···";
  byId("sentiment").textContent = text || label.charAt(0).toUpperCase() + label.slice(1);
}

async function analyze() {
  if (analyzeButton.disabled) return;
  const model = byId("model").value;
  analyzeButton.disabled = true;
  analyzeButton.textContent = "Analyzing…";
  message(byId("analysis-error"));
  prediction("", "Analyzing");
  byId("result-model").textContent = modelNames[model];
  byId("normalized").textContent = "";
  byId("edits").replaceChildren();
  try {
    const result = await request("/api/analyze", { text: textInput.value, model });
    prediction(result.sentiment);
    byId("normalized").textContent = result.normalized;
    byId("edits").replaceChildren(...result.edits.map((edit) => element("span", `${edit.from} → ${edit.to}`)));
  } catch (error) {
    prediction("", "No result");
    message(byId("analysis-error"), error.message);
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyze text";
  }
}

byId("analysis-form").addEventListener("submit", (event) => {
  event.preventDefault();
  analyze();
});
analyze();

function badge(label) {
  return element("span", labels.includes(label) ? label : "—", `badge ${labels.includes(label) ? label : ""}`);
}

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

let benchmarkData;
let currentSet = "uci";
function renderChart() {
  const overall = benchmarkData.report.sets[currentSet].overall;
  const models = Object.entries(overall);
  byId("benchmark-size").textContent = `${models[0][1].n} examples · Three balanced sentiment classes`;
  byId("model-chart").replaceChildren(...models.map(([model, metrics]) => {
    const row = element("div", undefined, "chart-model");
    row.append(
      element("h3", modelNames[model]),
      bar("Accuracy", metrics.accuracy, `${(metrics.accuracy * 100).toFixed(1)}%`),
      bar("Macro-F1", metrics.macro_f1, metrics.macro_f1.toFixed(3)),
    );
    return row;
  }));
}

function renderErrors() {
  const tag = byId("error-tag").value;
  const examples = benchmarkData.examples.filter((row) => tag === "all" || row.tags.split("|").includes(tag));
  const errors = examples.filter((row) => Object.keys(modelNames).some((model) => row[model] && row[model] !== row.label));
  const shown = tag === "all" ? errors : examples;
  byId("error-rows").replaceChildren(...shown.map((row) => {
    const tr = element("tr");
    tr.append(element("td", row.text));
    for (const [index, value] of [row.label, row.lexicon, row.spark, row.transformer].entries()) {
      const cell = element("td");
      cell.append(badge(value));
      if (index && value && value !== row.label) {
        cell.dataset.mismatch = "true";
        cell.setAttribute("aria-label", `${value}, missed the gold label`);
      }
      tr.append(cell);
    }
    return tr;
  }));
  byId("error-summary").textContent = `${errors.length} of ${examples.length} examples missed by at least one model.`;
}

document.querySelectorAll("[data-set]").forEach((button) => {
  button.addEventListener("click", () => {
    currentSet = button.dataset.set;
    document.querySelectorAll("[data-set]").forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
    renderChart();
  });
});
byId("error-tag").addEventListener("change", renderErrors);

async function loadBenchmarks() {
  try {
    benchmarkData = await request("/api/benchmark");
    const { report, examples, agreement } = benchmarkData;
    const cleaning = report.cleaning;
    const sets = Object.values(report.sets);
    byId("corpus-count").textContent = formatNumber.format(cleaning.retained_rows);
    byId("evaluation-count").textContent = sets.reduce((count, set) => count + Object.values(set.overall)[0].n, 0);
    byId("model-count").textContent = Object.keys(sets[0].overall).length;
    byId("cleaning").replaceChildren(...[
      ["Original UCI records", "source_rows"],
      ["Duplicate rows removed", "duplicate_rows"],
      ["Conflicting rows removed", "conflicting_rows"],
      ["Invalid rows removed", "invalid_rows"],
      ["Records retained", "retained_rows"],
    ].map(([label, key]) => {
      const row = element("div");
      row.append(element("dt", label), element("dd", formatNumber.format(cleaning[key] ?? 0)));
      return row;
    }));
    const tags = new Set(examples.flatMap((row) => row.tags.split("|")));
    byId("error-tag").append(...Object.entries(patternNames).filter(([key]) => tags.has(key)).map(([key, label]) => {
      const option = element("option", label);
      option.value = key;
      return option;
    }));
    byId("agreement-status").textContent = agreement
      ? `${agreement.items} items · ${agreement.percent_agreement}% agreement · Cohen’s κ ${agreement.cohens_kappa ?? "undefined"}`
      : "75 items per reviewer. Percent agreement and Cohen’s kappa are pending two completed sheets.";
    renderChart();
    renderErrors();
    byId("research-grid").hidden = false;
  } catch (error) {
    message(byId("benchmark-error"), `${error.message} Run python -m sentiment evaluate to generate the benchmark.`);
  }
}
loadBenchmarks();

const publishStatus = byId("publish-status");
const publishButton = byId("publish");
const kafkaStates = {
  connected: ["Kafka connected", "Broker connected"],
  connecting: ["Checking Kafka", "Checking broker connection"],
  setup: ["Kafka needs setup", "Broker connected. Create the project topics."],
  offline: ["Kafka offline", "Broker offline. Start Kafka to publish messages."],
  unavailable: ["Kafka unavailable", "Install the Kafka client from requirements.txt."],
};
let publishing = false;
let connected = false;
let pendingEvent;
let eventFingerprint = "";

function updatePublishButton() {
  publishButton.disabled = !connected || publishing;
  publishButton.textContent = publishing ? "Publishing…" : "Publish to Kafka";
}

function renderFeed(events) {
  const fingerprint = events.map((item) => item.offset).join(",");
  if (fingerprint === eventFingerprint) return;
  eventFingerprint = fingerprint;
  byId("event-count").textContent = `${events.length} ${events.length === 1 ? "event" : "events"}`;
  byId("feed").replaceChildren(...events.map((item) => {
    const row = element("article", undefined, "feed-item");
    const detail = element("div");
    const time = item.time ? formatTime.format(new Date(item.time)) + " · " : "";
    detail.append(element("p", item.text), element("small", `${time}Offset ${item.offset} · ${item.id.slice(0, 8)}`));
    row.append(detail, badge(item.sentiment));
    return row;
  }));
}

function displayKafka(state) {
  const [header, detail] = kafkaStates[state.status] || kafkaStates.unavailable;
  connected = state.status === "connected";
  document.querySelector(".connection").dataset.status = state.status;
  byId("top-status").textContent = header;
  byId("stream-connection").textContent = connected ? `${detail} · ${state.broker}` : detail;
  updatePublishButton();
  renderFeed(state.events);
  if (!pendingEvent) return;
  const result = state.events.find((event) => event.id === pendingEvent.id);
  if (result) {
    message(publishStatus, `Prediction received · ${result.sentiment}`, "info");
    pendingEvent = undefined;
  } else if (Date.now() > pendingEvent.deadline) {
    message(publishStatus, "Message published. Start the sentiment worker if no prediction arrives.");
    pendingEvent = undefined;
  }
}

async function pollKafka() {
  try {
    displayKafka(await request("/api/kafka"));
  } catch {
    displayKafka({ status: "offline", events: [] });
  } finally {
    setTimeout(pollKafka, 1800);
  }
}
pollKafka();

byId("publish-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (publishing || !connected) return;
  publishing = true;
  pendingEvent = undefined;
  updatePublishButton();
  message(publishStatus, "Sending text to Kafka…", "info");
  try {
    const result = await request("/api/kafka", { text: byId("stream-text").value });
    pendingEvent = { id: result.id, deadline: Date.now() + 20000 };
    message(publishStatus, "Published. Waiting for the worker prediction…", "info");
  } catch (error) {
    message(publishStatus, error.message);
  } finally {
    publishing = false;
    updatePublishButton();
  }
});
