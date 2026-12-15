"use strict";
const form = document.querySelector("#search");
const corpus = document.querySelector("#corpus");
const query = document.querySelector("#query");
const limit = document.querySelector("#limit");
const mode = document.querySelector("#mode");
const statusText = document.querySelector("#status");
const stats = document.querySelector("#stats");
const results = document.querySelector("#results");
const submit = form.querySelector("button");
let request = null;

function node(tag, value, cls) {
  const element = document.createElement(tag);
  if (value !== undefined) element.textContent = value;
  if (cls) element.className = cls;
  return element;
}

function showStatus(message, error = false) {
  statusText.textContent = message;
  statusText.classList.toggle("error", error);
}

function reset() {
  request?.abort();
  request = null;
  submit.disabled = false;
  results.replaceChildren();
  stats.hidden = true;
  showStatus("Choose a file and enter a query to begin.");
}

corpus.addEventListener("change", reset);
mode.addEventListener("change", reset);
limit.addEventListener("change", reset);
query.addEventListener("input", reset);

function showResults(data) {
  const line = data.line ? "Line " + data.line + ": " : "";
  showStatus(line + data.detail, !["ok", "no_lexical_match", "translation_unavailable"].includes(data.status));
  if (Number.isInteger(data.documents)) {
    stats.textContent = data.documents + " records · " + data.usable_english + " indexed in English";
    stats.hidden = false;
  }
  const modeLabel = data.mode === "hybrid" ? "Rank fusion" : "BM25";
  (data.results || []).forEach((hit, i) => {
    const item = node("li");
    const card = node("article");
    const heading = node("header");
    heading.append(node("h3", (i + 1) + ". " + hit.title),
      node("span", modeLabel + " " + hit.score.toFixed(4), "score"));
    card.append(heading, node("p", "ID: " + hit.id, "meta"));
    card.append(node("h4", "Matched terms"));
    const evidence = node("ul", undefined, "evidence");
    for (const [channel, detail] of Object.entries(hit.evidence)) {
      const name = channel === "native" ? "Original" : "Supplied English";
      evidence.append(node("li", name + " (rank " + detail.rank + "): " + detail.matches.join(", ")));
    }
    card.append(evidence);
    const sources = node("div", undefined, "sources");
    const native = node("div");
    native.append(node("h4", "Original text"), node("p", hit.text, "excerpt"));
    const english = node("div");
    english.append(node("h4", "Supplied English"), node("p", hit.english.trim() ? hit.english : "Not supplied.", "excerpt"));
    sources.append(native, english);
    card.append(sources);
    item.append(card);
    results.append(item);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  reset();
  const file = corpus.files[0];
  if (!file) return;
  if (file.size > 512 * 1024) return showStatus("File exceeds the 512 KiB limit.", true);
  const controller = new AbortController();
  request = controller;
  submit.disabled = true;
  showStatus("Searching…");
  let phase = "read";
  try {
    const bytes = await file.arrayBuffer();
    const decoded = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
    if (controller.signal.aborted) return;
    phase = "search";
    const response = await fetch("/search", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      signal: controller.signal,
      cache: "no-store",
      body: JSON.stringify({corpus: decoded, query: query.value, mode: mode.value, k: Number(limit.value)}),
    });
    const data = await response.json();
    if (!controller.signal.aborted) showResults(data);
  } catch (error) {
    if (!controller.signal.aborted) showStatus(
      phase === "read" ? "Could not read this file as UTF-8." : "Search could not connect to the local app.", true);
  } finally {
    if (request === controller) {
      request = null;
      submit.disabled = false;
    }
  }
});
