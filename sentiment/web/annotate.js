const byId = (id) => document.getElementById(id);
const labels = ["positive", "neutral", "negative"];
const keys = { 1: "positive", 2: "neutral", 3: "negative" };
let items = [];
let answers = {};
let index = 0;
let saving = false;

async function call(path, body) {
  const response = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "The page could not reach the labeling server.");
  return data;
}

function counts() {
  const done = Object.keys(answers).length;
  byId("count").textContent = `${done} of ${items.length} labeled`;
  byId("fill").style.width = `${items.length ? (done / items.length) * 100 : 0}%`;
  byId("track").setAttribute("aria-valuenow", String(Math.round((done / Math.max(items.length, 1)) * 100)));
  return done;
}

function show() {
  const item = items[index];
  byId("position").textContent = `Message ${index + 1} of ${items.length}`;
  byId("text").textContent = item.text;
  document.querySelectorAll(".choice").forEach((button) => {
    button.setAttribute("aria-pressed", String(answers[item.id] === button.dataset.label));
  });
  byId("back").disabled = index === 0;
  byId("next").textContent = answers[item.id] ? "Next →" : "Skip →";
  byId("saved").textContent = "";
  byId("error").hidden = true;
  counts();
}

function finishIfComplete() {
  if (counts() === items.length) {
    byId("card").hidden = true;
    byId("done").hidden = false;
    byId("annotate-title").textContent = "Finished";
    return true;
  }
  return false;
}

function go(step) {
  index = Math.min(items.length - 1, Math.max(0, index + step));
  show();
}

async function choose(label) {
  if (saving) return;
  saving = true;
  const item = items[index];
  byId("saved").textContent = "Saving…";
  try {
    await call("/api/label", { id: item.id, label });
    answers[item.id] = label;
    byId("saved").textContent = "Saved ✓";
    document.querySelectorAll(".choice").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.label === label)));
    counts();
    if (finishIfComplete()) return;
    if (index < items.length - 1) setTimeout(() => { if (items[index] === item) go(1); }, 220);
  } catch (error) {
    byId("saved").textContent = "";
    byId("error").textContent = `${error.message} Your answer was not saved. Press the same button to try again.`;
    byId("error").hidden = false;
  } finally {
    saving = false;
  }
}

document.querySelectorAll(".choice").forEach((button) => button.addEventListener("click", () => choose(button.dataset.label)));
byId("back").addEventListener("click", () => go(-1));
byId("next").addEventListener("click", () => go(1));
byId("review").addEventListener("click", () => {
  byId("done").hidden = true;
  byId("card").hidden = false;
  index = 0;
  show();
});
document.addEventListener("keydown", (event) => {
  if (byId("card").hidden || event.ctrlKey || event.metaKey || event.altKey) return;
  if (keys[event.key]) choose(keys[event.key]);
  else if (event.key === "ArrowLeft" || event.key === "Backspace") go(-1);
  else if (event.key === "ArrowRight") go(1);
});

(async function start() {
  try {
    const sheet = await call("/api/sheet");
    items = sheet.items;
    answers = sheet.labels;
    byId("annotate-title").textContent = `Annotator ${sheet.annotator.toUpperCase()}: label ${items.length} messages`;
    document.title = `Annotator ${sheet.annotator.toUpperCase()} · Roman Urdu Sentiment Lab`;
    const firstOpen = items.findIndex((item) => !answers[item.id]);
    index = firstOpen === -1 ? 0 : firstOpen;
    if (!finishIfComplete()) {
      byId("card").hidden = false;
      show();
    }
  } catch (error) {
    byId("count").textContent = "Could not load";
    byId("annotate-title").textContent = error.message;
  }
}());
