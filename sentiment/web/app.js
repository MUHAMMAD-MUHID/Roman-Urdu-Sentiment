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
  byId("original").textContent = "";
  byId("normalized").textContent = "";
  byId("edits").replaceChildren();
  try {
    const result = await request("/api/analyze", { text: textInput.value, model });
    prediction(result.sentiment);
    byId("original").textContent = result.original;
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
  const models = ["lexicon", "transformer"];
  phraseButton.disabled = phraseCase.disabled = true;
  byId("phrase-results").replaceChildren();
  byId("phrase-status").textContent = "Running both models…";
  const rows = await Promise.all(models.map(async (model) => {
    const row = element("tr");
    row.append(element("th", modelNames[model]));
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
  byId("phrase-status").textContent = "Comparison finished.";
  phraseButton.disabled = phraseCase.disabled = false;
});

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
  const selector = byId("matrix-model");
  const previous = selector.value;
  selector.replaceChildren(...models.map(([model]) => new Option(modelNames[model], model)));
  if (Object.hasOwn(overall, previous)) selector.value = previous;
  renderMatrix();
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

function renderErrors() {
  const filter = byId("error-tag");
  const examplesForSet = benchmarkData.examples.filter((row) => row.set === currentSet);
  const choices = new Set(examplesForSet.flatMap((row) => row.cause ? [row.cause] : row.tags.split("|").filter(Boolean)));
  const tag = choices.has(filter.value) ? filter.value : "all";
  filter.replaceChildren(new Option("All patterns", "all"), ...[...choices].sort().map((key) => new Option(patternNames[key] || key, key)));
  filter.value = tag;
  const examples = examplesForSet.filter((row) => tag === "all" || row.cause === tag || row.tags.split("|").includes(tag));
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
    tr.append(element("td", row.note ? `${row.cause}. ${row.note}` : "—"));
    return tr;
  }));
  const scope = currentSet === "uci" ? "Reviewed UCI sample · " : "";
  byId("error-summary").textContent = examples.length
    ? `${scope}${errors.length} of ${examples.length} examples missed by at least one model.`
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
  hosted: ["Kafka runs locally", "Open the local project to publish and follow live Kafka predictions."],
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
    return row;
  }) : [element("p", "Predictions will appear here as the worker processes messages.", "empty")]));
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
    message(publishStatus, `Prediction received · ${result.sentiment} · Event ${result.id}`, "info");
    pendingEvent = undefined;
  } else if (Date.now() > pendingEvent.deadline) {
    message(publishStatus, "Message published. Start the sentiment worker if no prediction arrives.");
    pendingEvent = undefined;
  }
  updatePublishButton();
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
