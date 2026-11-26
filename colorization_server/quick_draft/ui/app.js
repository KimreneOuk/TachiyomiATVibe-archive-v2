/* Quick draft UI: talks to the loopback API in app.py. */
const $ = (selector) => document.querySelector(selector);
const el = {
  recipe: $("#recipe"), engine: $("#engine"), pick: $("#pick"), file: $("#file"),
  sat: $("#sat"), satOut: $("#satOut"), notice: $("#notice"), clear: $("#clear"), saveAll: $("#saveAll"),
  list: $("#list"), empty: $("#empty"), viewer: $("#viewer"), ba: $("#ba"), before: $("#before"),
  after: $("#after"), meta: $("#meta"), saveOne: $("#saveOne"), outFolder: $("#outFolder"),
  drop: $("#drop"),
};

let state = { items: [], saturation: 0.5, busy: false, engine: {}, outputFolder: "" };
let selectedId = null;
let rendered = "";
let ready = false;
let satTimer = null;
let satDirty = false;
let noticeTimer = null;
const rows = new Map();

async function call(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `${response.status} ${response.statusText}`);
  return body;
}

function itemById(id) {
  return state.items.find((item) => item.id === id) || null;
}

function onGpu(device) {
  return !String(device).startsWith("cpu");
}

function statusText(item) {
  if (item.status === "queued") return "Queued";
  if (item.status === "running") return "Drafting…";
  if (item.status === "error") return item.error;
  return `Done in ${item.seconds} s on ${onGpu(item.device) ? "GPU" : "CPU"}`;
}

function syncRow(item) {
  let row = rows.get(item.id);
  if (!row) {
    row = document.createElement("div");
    row.className = "item";
    row.dataset.id = item.id;
    row.innerHTML = '<div class="thumb empty"></div><div class="info"><div class="name"></div>'
      + '<div class="status"></div></div><button class="save" title="Save to Downloads" hidden>Save'
      + '</button><button class="remove" title="Remove">&times;</button>';
    rows.set(item.id, row);
  }
  row.classList.toggle("selected", item.id === selectedId);
  const name = row.querySelector(".name");
  if (name.textContent !== item.name) {
    name.textContent = item.name;
    name.title = item.name;
  }
  const status = row.querySelector(".status");
  const text = statusText(item);
  if (status.textContent !== text) {
    status.textContent = text;
    status.title = text;
    status.className = `status ${item.status === "done" ? "ok" : item.status === "error" ? "err" : ""}`;
  }
  row.querySelector(".save").hidden = item.status !== "done";
  const slot = row.firstElementChild;
  if (item.status === "done") {
    const src = `/api/items/${item.id}/thumb?sat=${state.saturation}&rev=${item.rev}`;
    if (slot.tagName !== "IMG" || slot.getAttribute("src") !== src) {
      const img = new Image();
      img.className = "thumb";
      img.alt = "";
      img.src = src;
      slot.replaceWith(img);
    }
  } else if (slot.tagName === "IMG") {
    const div = document.createElement("div");
    div.className = "thumb empty";
    slot.replaceWith(div);
  }
  return row;
}

function syncList() {
  if (!itemById(selectedId)) {
    selectedId = (state.items.find((item) => item.status === "done") || state.items[0] || {}).id || null;
  }
  const order = state.items.map(syncRow);
  for (const [id, row] of rows) {
    if (!itemById(id)) {
      row.remove();
      rows.delete(id);
    }
  }
  order.forEach((row, index) => {
    if (el.list.children[index] !== row) el.list.insertBefore(row, el.list.children[index] || null);
  });
}

function showSelected() {
  const item = itemById(selectedId);
  el.empty.hidden = Boolean(item);
  el.viewer.hidden = !item;
  if (!item) return;
  const done = item.status === "done";
  el.ba.classList.toggle("pending", !done);
  const before = `/api/items/${item.id}/original`;
  if (el.before.getAttribute("src") !== before) el.before.src = before;
  const after = done ? `/api/items/${item.id}/preview?sat=${state.saturation}&rev=${item.rev}` : before;
  if (el.after.getAttribute("src") !== after) el.after.src = after;
  el.saveOne.disabled = !done;
  const title = document.createElement("div");
  title.className = "title";
  title.textContent = item.name;
  const detail = document.createElement("div");
  detail.className = "detail";
  detail.textContent = done
    ? `${item.width} × ${item.height} · ${item.seconds} s on ${onGpu(item.device) ? "GPU" : "CPU"}`
      + ` · saturation ${Math.round(state.saturation * 100)}%`
    : statusText(item);
  el.meta.replaceChildren(title, detail);
  if (done && item.savedPath) {
    const saved = document.createElement("div");
    saved.className = "saved";
    saved.textContent = `Saved to ${item.savedPath}`;
    el.meta.append(saved);
  }
}

function syncChrome() {
  const engine = state.engine;
  let text;
  if (!engine.loaded) text = state.busy ? "Loading model…" : "Model not loaded";
  else if (state.busy) text = `Drafting on ${onGpu(engine.device) ? "GPU" : "CPU"}`;
  else text = engine.parked ? "Model on CPU (parked)" : `Model on ${onGpu(engine.device) ? "GPU" : "CPU"}`;
  el.engine.textContent = text;
  const done = state.items.filter((item) => item.status === "done").length;
  el.saveAll.disabled = done === 0;
  el.saveAll.textContent = done ? `Save all (${done})` : "Save all";
  el.clear.disabled = done === 0 && !state.items.some((item) => item.status === "error");
}

function render() {
  syncList();
  showSelected();
  syncChrome();
}

async function refresh() {
  const next = await call("/api/state");
  if (!ready) {
    ready = true;
    el.sat.value = Math.round(next.saturation * 100);
    el.satOut.textContent = `${el.sat.value}%`;
    el.recipe.textContent = next.recipe;
    el.outFolder.textContent = next.outputFolder;
  }
  state = { ...next, saturation: satDirty ? state.saturation : next.saturation };
  const key = JSON.stringify([state.items, state.saturation, state.engine, state.busy]);
  if (key !== rendered) {
    rendered = key;
    render();
  }
}

function notice(text, tone = "") {
  el.notice.textContent = text;
  el.notice.className = `notice ${tone}`;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => {
    el.notice.textContent = "";
  }, tone === "err" ? 12000 : 7000);
}

async function flushSaturation() {
  clearTimeout(satTimer);
  satTimer = null;
  if (!satDirty) return;
  satDirty = false;
  const value = Number(el.sat.value) / 100;
  try {
    state.saturation = (await call("/api/saturation", {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ saturation: value }),
    })).saturation;
  } catch (error) {
    notice(error.message, "err");
  }
  render();
}

el.sat.addEventListener("input", () => {
  satDirty = true;
  state.saturation = Number(el.sat.value) / 100;
  el.satOut.textContent = `${el.sat.value}%`;
  const item = itemById(selectedId);
  if (item && item.status === "done") {
    el.after.src = `/api/items/${item.id}/preview?sat=${state.saturation}&rev=${item.rev}`;
    showSelected();
  }
  clearTimeout(satTimer);
  satTimer = setTimeout(flushSaturation, 150);
});

function setDivider(clientX) {
  const box = el.ba.getBoundingClientRect();
  const x = Math.min(1, Math.max(0, (clientX - box.left) / box.width));
  el.ba.style.setProperty("--x", `${(x * 100).toFixed(2)}%`);
}

el.ba.addEventListener("pointerdown", (event) => {
  if (el.ba.classList.contains("pending")) return;
  el.ba.setPointerCapture(event.pointerId);
  setDivider(event.clientX);
});
el.ba.addEventListener("pointermove", (event) => {
  if (el.ba.hasPointerCapture(event.pointerId)) setDivider(event.clientX);
});

async function upload(files) {
  if (!files.length) return;
  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);
  notice(`Adding ${files.length} page${files.length === 1 ? "" : "s"}…`);
  try {
    const result = await call("/api/images", { method: "POST", body: form });
    if (!selectedId && result.added.length) selectedId = result.added[0];
    await refresh();
    if (result.rejected.length) {
      notice(`${result.rejected.length} not added: `
        + result.rejected.map((item) => `${item.name} (${item.reason})`).join("; "), "err");
    } else {
      notice(`Added ${result.added.length}.`, "ok");
    }
  } catch (error) {
    notice(error.message, "err");
  }
}

async function saveOne(id) {
  await flushSaturation();
  const path = (await call(`/api/items/${id}/save`, { method: "POST" })).path;
  const item = itemById(id);
  if (item) item.savedPath = path;
  syncRow(item);
  showSelected();
  notice(`Saved to ${path}`, "ok");
}

async function saveAll() {
  await flushSaturation();
  const result = await call("/api/save-all", { method: "POST" });
  const saved = Object.keys(result.saved).length;
  const failed = Object.keys(result.failed).length;
  notice(`${saved} saved to ${state.outputFolder}${failed ? `; ${failed} failed` : ""}`, failed ? "err" : "ok");
  await refresh();
}

const report = (error) => notice(error.message, "err");

el.list.addEventListener("click", (event) => {
  const row = event.target.closest(".item");
  if (!row) return;
  const id = row.dataset.id;
  if (event.target.closest(".remove")) {
    call(`/api/items/${id}`, { method: "DELETE" }).then(refresh).catch(report);
  } else if (event.target.closest(".save")) {
    saveOne(id).catch(report);
  } else if (selectedId !== id) {
    selectedId = id;
    for (const [rowId, other] of rows) other.classList.toggle("selected", rowId === id);
    showSelected();
  }
});
el.saveOne.addEventListener("click", () => saveOne(selectedId).catch(report));
el.saveAll.addEventListener("click", () => saveAll().catch(report));
el.clear.addEventListener("click", () => call("/api/clear", { method: "POST" })
  .then((result) => notice(`Removed ${result.removed} finished page${result.removed === 1 ? "" : "s"}.`))
  .then(refresh).catch(report));
el.pick.addEventListener("click", () => el.file.click());
el.file.addEventListener("change", () => {
  upload(el.file.files);
  el.file.value = "";
});

let dragDepth = 0;
const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes("Files");
window.addEventListener("dragenter", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  dragDepth += 1;
  el.drop.hidden = false;
});
window.addEventListener("dragover", (event) => {
  if (hasFiles(event)) event.preventDefault();
});
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) el.drop.hidden = true;
});
window.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  el.drop.hidden = true;
  upload(event.dataTransfer?.files || []);
});

refresh().catch(() => {
  el.engine.textContent = "Server not reachable";
}).finally(() => setInterval(() => refresh().catch(() => {
  el.engine.textContent = "Server not reachable";
}), 800));
