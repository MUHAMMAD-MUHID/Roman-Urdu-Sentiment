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
  const view = ["overview", "playground", "benchmarks", "stream"].includes(id) ? id : "overview";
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

let methods = ["lexicon", "transformer"];
const methodsReady = request("/api/methods").then((data) => { methods = data.methods; }).catch(() => {});
let runId = 0;

function methodCard(method) {
  const card = element("article", undefined, "method-card");
  card.dataset.state = "loading";
  card.append(element("h3", modelNames[method]), element("strong", "Analyzing", "method-label"), element("small", "", "method-time"));
  return card;
}

function fillCard(card, label, detail) {
  card.dataset.state = label ? "done" : "error";
  card.dataset.label = label || "";
  card.querySelector(".method-label").textContent = label ? `${symbols[label]} ${label}` : "No result";
  card.querySelector(".method-time").textContent = detail;
}

function annotatorNote(agreement) {
  return agreement.annotators === "ai"
    ? " · labeled by two AI passes, not people, so agreement is likely higher than between humans"
    : "";
}

function showAgreement(labelsFound) {
  const note = byId("agreement");
  note.hidden = labelsFound.length < 2;
  if (note.hidden) return;
  const same = new Set(labelsFound).size === 1;
  note.dataset.state = same ? "agree" : "disagree";
  note.textContent = same
    ? `All ${labelsFound.length} methods agree: ${labelsFound[0]}.`
    : `The methods disagree: ${[...new Set(labelsFound)].join(", ")}. Compare their errors in Benchmarks.`;
}

async function analyze() {
  const current = ++runId;
  await methodsReady;
  const cards = methods.map(methodCard);
  byId("method-results").replaceChildren(...cards);
  byId("agreement").hidden = true;
  message(byId("analysis-error"));
  byId("original").textContent = "";
  byId("normalized").textContent = "";
  byId("edits").replaceChildren();
  const text = textInput.value;
  const found = await Promise.all(methods.map(async (method, index) => {
    const started = performance.now();
    try {
      const result = await request("/api/analyze", { text, model: method });
      if (current !== runId) return null;
      fillCard(cards[index], result.sentiment, `${Math.round(performance.now() - started)} ms`);
      byId("original").textContent = result.original;
      byId("normalized").textContent = result.normalized;
      byId("edits").replaceChildren(...result.edits.map((edit) => element("span", `${edit.from} → ${edit.to}`)));
      return result.sentiment;
    } catch (error) {
      if (current === runId) fillCard(cards[index], "", error.message);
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
  const models = methods;
  phraseButton.disabled = phraseCase.disabled = true;
  byId("phrase-results").replaceChildren();
  byId("phrase-status").textContent = "Running every method…";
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
  byId("benchmark-size").textContent = `${models[0][1].n} examples · Three balanced sentiment classes${currentSet === "silver" ? " · Labels from a second, LLM-assisted source" : ""}`;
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

function statsFor(set) {
  return benchmarkData?.stats?.sets?.[set];
}

function rangeText(model, set = currentSet) {
  const found = statsFor(set)?.models?.[model];
  if (!found) return "";
  const { accuracy, macro_f1: f1 } = found;
  return `95% range: accuracy ${(accuracy.low * 100).toFixed(0)}–${(accuracy.high * 100).toFixed(0)}% · macro-F1 ${f1.low.toFixed(2)}–${f1.high.toFixed(2)}`;
}

function renderPairs() {
  const pairs = statsFor(currentSet)?.pairs;
  if (!pairs) {
    byId("pair-table").replaceChildren(element("p", "Run python -m sentiment stats to compute significance tests.", "empty"));
    return;
  }
  const table = element("table", undefined, "pair-table");
  const header = table.createTHead().insertRow();
  for (const text of ["Method A", "Method B", "Only A right", "Only B right", "p-value", "Verdict"]) {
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

function renderOverview() {
  const { report, stats, agreement } = benchmarkData;
  const cleaning = report.cleaning;
  const total = cleaning.retained_rows + (cleaning.silver?.retained_rows ?? 0);
  byId("step-data").textContent = `${formatNumber.format(total)} cleaned comments from two public corpora, plus ${report.sets.challenge.overall.lexicon.n} authored mixed-language examples.`;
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
        : "Clearly better than every other method here.", "finding-note"));
      card.append(element("small", rangeText(bestModel, set), "range-note"));
    }
    return card;
  }));
  const done = Boolean(agreement);
  const items = [
    [true, "Find Roman Urdu and mixed Urdu–English text", `${formatNumber.format(total)} public comments and ${report.sets.challenge.overall.lexicon.n} authored examples`],
    [true, "Clean inconsistent spellings", "Spelling aliases, duplicate and conflict removal. See the Playground."],
    [done, "Label a sample with two annotators and report agreement", done
      ? `${agreement.items} items · ${agreement.percent_agreement}% agreement · Cohen’s κ ${agreement.cohens_kappa}${annotatorNote(agreement)}`
      : "Pending: two people label 75 messages with python -m sentiment annotate a / b"],
    [true, "Extend a lexicon", "Three stages, each scored separately in the report"],
    [true, "TF-IDF with a Spark MLlib classifier", "Trained on UCI alone and on UCI plus a second corpus"],
    [true, "A pre-trained multilingual model", "XLM-R used as is, and fine-tuned on a Kaggle GPU (two versions)"],
    [true, "Compare accuracy and F1", "Benchmarks tab, with 95% ranges and significance tests"],
    [true, "Detailed error analysis", "Slices by language pattern, a 30-case structured review, challenge cases"],
    [true, "Live stream through Kafka", "Live stream tab, Spark Structured Streaming job, load test"],
  ];
  byId("requirements").replaceChildren(...items.map(([ok, title, detail]) => {
    const row = element("li");
    row.dataset.state = ok ? "done" : "pending";
    const status = element("span", ok ? "Done" : "Pending", "status");
    const text = element("div");
    text.append(element("b", title), element("small", detail));
    row.append(status, text);
    return row;
  }));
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
    byId("corpus-count").textContent = formatNumber.format(cleaning.retained_rows + (cleaning.silver?.retained_rows ?? 0));
    byId("evaluation-count").textContent = sets.reduce((count, set) => count + Object.values(set.overall)[0].n, 0);
    byId("model-count").textContent = Object.keys(sets[0].overall).length;
    const silver = cleaning.silver;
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
      ? `${agreement.items} items · ${agreement.percent_agreement}% agreement · Cohen’s κ ${agreement.cohens_kappa ?? "undefined"}${annotatorNote(agreement)}`
      : "75 items per reviewer. Percent agreement and Cohen’s kappa are pending two completed sheets.";
    renderChart();
    renderErrors();
    renderOverview();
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
    if (item.predictions) {
      const votes = element("div", undefined, "feed-votes");
      for (const [method, label] of Object.entries(item.predictions)) {
        const vote = badge(label);
        vote.title = modelNames[method] || method;
        vote.textContent = `${(modelNames[method] || method).split(" ")[0]}: ${label}`;
        votes.append(vote);
      }
      detail.append(votes);
    }
    return row;
  }) : [element("p", "Predictions will appear here as the worker processes messages.", "empty")]));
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
  byId("lake-status").textContent = `${formatNumber.format(summary.batches)} micro-batches · updated ${formatTime.format(new Date(summary.updated_at))}`;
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
    row.append(element("th", modelNames[method] || method));
    for (const label of ["positive", "neutral", "negative"]) row.append(element("td", formatNumber.format(counts[label] || 0)));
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
  renderLake(state.summary);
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
