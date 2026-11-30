const API_BASE_URL = new URLSearchParams(location.search).get("api") ||
  (/^(localhost|127\.0\.0\.1)$/.test(location.hostname)
    ? "http://localhost:8787"
    : "https://bcfs-survey-api.zywang.workers.dev");

// Dimensions and definitions follow the paper's human evaluation protocol.
const DIMENSIONS = [
  { id: "consistency", label: "Consistency", help: "Are the summary's claims supported by the source article?" },
  { id: "relevance", label: "Relevance", help: "Does the summary capture the most important source information?" },
  { id: "coherence", label: "Coherence", help: "Do the sentences form a logically organized and connected summary?" },
  { id: "clarity", label: "Clarity", help: "Is the summary readable and easy to understand?" },
  { id: "conciseness", label: "Conciseness", help: "Does the summary avoid unnecessary or repetitive information?" },
];

const state = { name: "", items: [], saved: {}, index: 0 };
const $ = (id) => document.getElementById(id);

function paragraphs(el, text) {
  el.replaceChildren();
  for (const part of String(text || "").split(/\n+/).filter((p) => p.trim())) {
    const p = document.createElement("p");
    p.textContent = part;
    el.appendChild(p);
  }
}

function show(view) {
  for (const id of ["startView", "surveyView", "doneView"]) $(id).classList.toggle("hidden", id !== view);
  window.scrollTo(0, 0);
}

function renderGuide() {
  for (const d of DIMENSIONS) {
    const li = document.createElement("li");
    li.innerHTML = `<strong></strong>: <span></span>`;
    li.querySelector("strong").textContent = d.label;
    li.querySelector("span").textContent = d.help;
    $("guideList").appendChild(li);
  }
}

function renderRatingRows() {
  const body = $("ratingBody");
  body.replaceChildren();
  for (const d of DIMENSIONS) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.innerHTML = `<div class="dim"></div><div class="dim-help"></div>`;
    th.querySelector(".dim").textContent = d.label;
    th.querySelector(".dim-help").textContent = d.help;
    tr.appendChild(th);
    for (const side of ["A", "B"]) {
      const td = document.createElement("td");
      const group = document.createElement("div");
      group.className = "scale";
      for (let v = 1; v <= 5; v += 1) {
        const label = document.createElement("label");
        const input = document.createElement("input");
        input.type = "radio";
        input.name = `${side}_${d.id}`;
        input.value = String(v);
        label.append(input, document.createTextNode(String(v)));
        group.appendChild(label);
      }
      td.appendChild(group);
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
}

function renderNav() {
  const nav = $("itemNav");
  nav.replaceChildren();
  state.items.forEach((item, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `Item ${i + 1}`;
    b.className = [state.saved[item.eval_id] ? "done" : "", i === state.index ? "current" : ""].join(" ");
    b.addEventListener("click", () => openItem(i));
    nav.appendChild(b);
  });
  const done = state.items.filter((it) => state.saved[it.eval_id]).length;
  $("progressCount").textContent = `${done} / ${state.items.length} saved`;
  $("progressBar").style.width = `${(100 * done) / state.items.length}%`;
}

function openItem(i) {
  state.index = i;
  const item = state.items[i];
  $("itemTitle").textContent = `Item ${i + 1} of ${state.items.length}`;
  $("itemDataset").textContent = item.dataset === "Multi-News" ? "Multiple source articles" : "Single source article";
  paragraphs($("sourceText"), item.source_text);
  paragraphs($("referenceText"), item.reference_summary);
  paragraphs($("summaryA"), item.summary_A);
  paragraphs($("summaryB"), item.summary_B);
  $("itemForm").reset();
  const saved = state.saved[item.eval_id];
  if (saved) {
    $("itemForm").querySelector(`input[name="preference"][value="${saved.preference}"]`).checked = true;
    for (const [col, v] of Object.entries(saved.ratings)) {
      const input = $("itemForm").querySelector(`input[name="${col}"][value="${v}"]`);
      if (input) input.checked = true;
    }
    $("comment").value = saved.comment || "";
  }
  $("prevButton").disabled = i === 0;
  $("saveMessage").textContent = "";
  renderNav();
  window.scrollTo(0, 0);
}

function collect() {
  const form = $("itemForm");
  const pref = form.querySelector('input[name="preference"]:checked');
  const ratings = {};
  const missing = [];
  for (const side of ["A", "B"]) {
    for (const d of DIMENSIONS) {
      const col = `${side}_${d.id}`;
      const checked = form.querySelector(`input[name="${col}"]:checked`);
      if (checked) ratings[col] = Number(checked.value);
      else missing.push(`${d.label} (${side})`);
    }
  }
  if (!pref) missing.unshift("overall preference");
  return { preference: pref?.value, ratings, comment: $("comment").value.trim(), missing };
}

async function api(path, body) {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function onStart(event) {
  event.preventDefault();
  const name = $("nameInput").value.trim();
  if (!name) return;
  $("startMessage").textContent = "Loading...";
  try {
    const data = await api("/api/r2/start", { name });
    state.name = data.name;
    state.items = data.items;
    state.saved = data.saved || {};
    try { localStorage.setItem("kean_nlp_r2_name", data.name); } catch (e) { /* storage unavailable */ }
    $("whoami").textContent = data.name;
    $("startMessage").textContent = "";
    const firstOpen = state.items.findIndex((it) => !state.saved[it.eval_id]);
    if (firstOpen === -1) {
      show("doneView");
    } else {
      show("surveyView");
      openItem(firstOpen);
    }
  } catch (err) {
    $("startMessage").textContent = `Could not start: ${err.message}. Please try again.`;
  }
}

async function onSave(event) {
  event.preventDefault();
  const item = state.items[state.index];
  const answer = collect();
  if (answer.missing.length) {
    $("saveMessage").textContent = `Please complete: ${answer.missing.join(", ")}.`;
    return;
  }
  $("saveButton").disabled = true;
  $("saveMessage").textContent = "Saving...";
  try {
    await api("/api/r2/save", { name: state.name, eval_id: item.eval_id, ...answer });
    state.saved[item.eval_id] = { preference: answer.preference, ratings: answer.ratings, comment: answer.comment };
    const next = state.items.findIndex((it, i) => i > state.index && !state.saved[it.eval_id]);
    const anyOpen = state.items.findIndex((it) => !state.saved[it.eval_id]);
    if (next !== -1) openItem(next);
    else if (anyOpen !== -1) openItem(anyOpen);
    else show("doneView");
  } catch (err) {
    $("saveMessage").textContent = `Not saved: ${err.message}. Please try again.`;
  } finally {
    $("saveButton").disabled = false;
  }
}

renderGuide();
renderRatingRows();
try { $("nameInput").value = localStorage.getItem("kean_nlp_r2_name") || ""; } catch (e) { /* storage unavailable */ }
$("startForm").addEventListener("submit", onStart);
$("itemForm").addEventListener("submit", onSave);
$("prevButton").addEventListener("click", () => state.index > 0 && openItem(state.index - 1));
$("reviewButton").addEventListener("click", () => { show("surveyView"); openItem(0); });
