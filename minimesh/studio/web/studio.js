import {el, markdown, activityLog} from "./render.js";

const $ = id => document.getElementById(id);
const finite = Number.isFinite;
const fmt = (value, digits = 0) => finite(value) ? value.toFixed(digits) : "—";
const GiB = 2 ** 30;
const WIRED_CEILING = 12.5 * GiB;   // Fallback when a node does not report effective_wired_limit.
const defaultNodes = ["mini01", "mini02", "mini03", "mini04", "mini05", "mini06", "mini07"];
const modelLabels = {
  "moe-35b-adaptive": "35B-A3B MoE · Adaptive K",
  "moe-35b-k3": "35B-A3B MoE · Fixed K3",
  "dense-27b-q8-tp-spec": "27B Q8 · TP2×PP3",
  "dense-27b-q8-pp7": "27B Q8 · PP7 BF16",
  "qwen4-35b-a3b": "Qwen4-35B-A3B"
};
const demos = {
  cluster: "Use inspect_cluster to report the active preset, node count, live GPU power and clocks, available RAM and TB4 link health. Give a short summary.",
  python: "Call run_python once with this Python code: plot_bars([0.310, 0.524, 0.875], ['TB4 median', 'GigE min', 'GigE max']). The tool displays the chart. Then give a one-sentence caption in milliseconds. The values are published control-frame RTTs from docs/GATE8A_TB4_FABRIC.md line 23.",
  news: "Find three recent news stories about Apple MLX. Give a short summary with sources, dates and links.",
  memory: "Save a project note titled 'MiniMesh Studio memory demo' with content 'Studio stores project notes on mini01.' and tag 'studio-demo' using mcp__local_memory__remember_note. Then call mcp__local_memory__search_memory for that note and report the saved ID and content."
};
const icons = {
  sun: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="2.75"/><path d="M8 1.75v1.5M8 12.75v1.5M1.75 8h1.5M12.75 8h1.5M3.6 3.6l1.05 1.05M11.35 11.35l1.05 1.05M3.6 12.4l1.05-1.05M11.35 4.65l1.05-1.05"/></svg>',
  moon: '<svg viewBox="0 0 16 16"><path d="M13.25 9.6A5.5 5.5 0 0 1 6.4 2.75a5.5 5.5 0 1 0 6.85 6.85Z"/></svg>'
};

let state = {}, telemetry = {}, selectedNode = "mini01", pending = false;
let history = [], responses = [], statusRequest;
let switching = false, images = [], turnCount = 0, activeAbort = null;
const ledgerRows = new Map();
const swapBaseline = {session: null, nodes: {}};

const vision = () => state.presets?.[state.active]?.engine_family === "qwen4";
const ready = () => !switching && state.state === "ready";
const modelLabel = id => modelLabels[id] || state.presets?.[id]?.label || id;
const error = text => { $("error").textContent = text || ""; };

function fmtBytes(bytes) {
  if (!finite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return Math.round(bytes) + " B";
  if (bytes < 1024 ** 2) return (bytes / 1024).toFixed(1) + " KiB";
  if (bytes < GiB) return (bytes / 1024 ** 2).toFixed(1) + " MiB";
  return (bytes / GiB).toFixed(2) + " GiB";
}

function setMetric(id, label, value) {
  const node = $(id);
  node.replaceChildren(el("b", label), document.createTextNode(value));
}

function newId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), x => x.toString(16).padStart(2, "0")).join("");
}
let sid = newId(), files = [], fileBusy = false, sessionActive = false;
const sessionPath = () => "/api/sessions/" + sid;

/* Theme: system preference until the user chooses; choice persists in localStorage. */
const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
function applyTheme(mode, persist = false) {
  const value = mode === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = value;
  $("theme").value = value;
  $("themeToggle").innerHTML = value === "dark" ? icons.sun : icons.moon;
  $("themeToggle").title = "Switch to " + (value === "dark" ? "light" : "dark") + " theme";
  $("themeToggle").setAttribute("aria-label", $("themeToggle").title);
  if (persist) localStorage.setItem("minimesh.theme", value);
}
const savedTheme = localStorage.getItem("minimesh.theme");
applyTheme(savedTheme === "dark" || savedTheme === "light" ? savedTheme : (systemDark.matches ? "dark" : "light"));
systemDark.addEventListener?.("change", e => {
  const stored = localStorage.getItem("minimesh.theme");
  if (stored !== "dark" && stored !== "light") applyTheme(e.matches ? "dark" : "light");
});
$("theme").onchange = () => applyTheme($("theme").value, true);
$("themeToggle").onclick = () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true);

/* Sidebar: collapsible on desktop, drawer below 860px. */
const narrowMedia = window.matchMedia("(max-width: 859px)");
function setRailOpen(open) {
  $("rail").hidden = !open;
  $("railBackdrop").hidden = !(open && narrowMedia.matches);
  $("panel").setAttribute("aria-expanded", String(open));
  $("panel").title = (open ? "Hide" : "Show") + " sidebar";
  $("panel").setAttribute("aria-label", $("panel").title);
}
if (narrowMedia.matches) setRailOpen(false);
narrowMedia.addEventListener?.("change", e => setRailOpen(!e.matches));
$("panel").onclick = () => setRailOpen($("rail").hidden);
$("railBackdrop").onclick = () => setRailOpen(false);

function showFiles() {
  const pills = $("filePills");
  pills.replaceChildren();
  for (const file of files) {
    const size = file.bytes < 1024 ? file.bytes + " B" : Math.ceil(file.bytes / 1024) + " KB";
    const pill = el("button", undefined, "file-pill");
    pill.type = "button";
    pill.disabled = pending || fileBusy;
    pill.title = (file.staged ? "Attached to next message" : "In sandbox") + " · Remove " + file.filename;
    pill.append(el("span", file.filename + " · " + size, "pill-name"), el("span", "×", "pill-remove"));
    pill.onclick = () => fileAction(async () => {
      const r = await fetch(sessionPath() + "/files/" + encodeURIComponent(file.filename), {method: "DELETE"});
      if (!r.ok) throw Error((await r.json()).error.message);
      files = files.filter(f => f !== file);
    });
    pills.append(pill);
  }
  pills.hidden = !files.length;
  $("resetSandbox").hidden = !sessionActive;
}

async function fileAction(fn) {
  if (fileBusy || pending) return;
  fileBusy = true; error(""); updateControls(); showFiles();
  try { await fn(); } catch (err) { error(err.message); }
  finally { fileBusy = false; showFiles(); updateControls(); }
}

function upload(items) {
  return fileAction(async () => {
    for (const file of items) {
      if (file.size > 10 * 1024 ** 2) throw Error("Each file must be at most 10 MiB.");
      const content = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(Error("Could not read " + file.name));
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.readAsDataURL(file);
      });
      const result = await json(sessionPath() + "/files", {filename: file.name, content_base64: content});
      files.push({...result, staged: true}); sessionActive = true;
    }
  });
}
$("attach").onclick = () => $("fileInput").click();
$("fileInput").onchange = () => {
  const items = [...$("fileInput").files]; $("fileInput").value = ""; upload(items);
};

function showImages() {
  const tray = $("imagePills");
  tray.hidden = !vision() || !images.length;
  tray.replaceChildren(...images.map(item => {
    const button = el("button", undefined, "file-pill");
    const preview = el("img");
    preview.src = item.url; preview.alt = "";
    button.type = "button"; button.disabled = pending || fileBusy;
    button.setAttribute("aria-label", "Remove " + item.name);
    button.append(preview, el("span", item.name, "pill-name"), el("span", "×", "pill-remove"));
    button.onclick = () => { images = images.filter(image => image !== item); showImages(); };
    return button;
  }));
}

function stageImages(items) {
  return fileAction(async () => {
    if (!vision()) throw Error("Select Qwen4 to attach images.");
    const sent = history.flatMap(m => Array.isArray(m.content) ? m.content : []).filter(p => p.type === "image_url");
    const next = [...images];
    for (const file of items) {
      if (!/^image\/(png|jpeg|webp)$/.test(file.type) || file.size > 4 * 1024 ** 2)
        throw Error("Select a PNG, JPEG, or WebP of at most 4 MiB.");
      const url = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(Error("Could not read " + file.name));
        reader.onload = () => resolve(reader.result);
        reader.readAsDataURL(file);
      });
      next.push({name: file.name || "pasted-image.png", url});
    }
    if (next.length + sent.length > 4 || [...sent.map(p => p.image_url), ...next]
      .reduce((bytes, item) => bytes + item.url.length, 0) > 11 * 1024 ** 2)
      throw Error("Image limit reached. Start a new chat to send more images.");
    images = next;
  });
}
$("attachImage").onclick = () => $("imageInput").click();
$("imageInput").onchange = () => { stageImages([...$("imageInput").files]); $("imageInput").value = ""; };
$("prompt").onpaste = e => {
  const items = [...e.clipboardData.files].filter(file => file.type.startsWith("image/"));
  if (vision() && items.length) stageImages(items);
};
const dropPane = document.querySelector(".chat-pane");
for (const type of ["dragenter", "dragover"]) dropPane.addEventListener(type, e => {
  if (!e.dataTransfer.types.includes("Files")) return;
  e.preventDefault(); dropPane.classList.add("dragging");
});
dropPane.addEventListener("dragleave", e => {
  if (!dropPane.contains(e.relatedTarget)) dropPane.classList.remove("dragging");
});
dropPane.addEventListener("drop", e => {
  e.preventDefault(); dropPane.classList.remove("dragging");
  const items = [...e.dataTransfer.files];
  const pictures = items.filter(file => file.type.startsWith("image/"));
  const documents = items.filter(file => !file.type.startsWith("image/"));
  if (pictures.length) stageImages(pictures).then(() => { if (documents.length) upload(documents); });
  else if (documents.length) upload(documents);
});
$("resetSandbox").onclick = () => fileAction(async () => {
  await json(sessionPath() + "/reset", {});
  sid = newId(); files = []; sessionActive = false;
  history = history.map(({attachments, ...message}) => message);
});

let inspectorKey;
async function refreshTools() {
  try {
    const {servers, error: configError} = await json("/api/mcp/status");
    if (configError) throw Error(configError);
    const entries = Object.entries(servers);
    const connected = entries.filter(([, server]) => server.state === "ready");
    $("toolCount").textContent = "MCP · " + connected.length;
    $("toolTotal").textContent = "3 built-in · " + connected.reduce((n, [, s]) => n + Object.keys(s.tools).length, 0) + " MCP";
    const key = JSON.stringify(servers);
    if (key === inspectorKey) return;
    const expanded = new Set([...$("mcpList").querySelectorAll("details[open]")].map(d => d.dataset.name));
    const rows = entries.map(([name, server]) => {
      const row = el("details"), head = el("summary");
      row.dataset.name = name;
      row.open = expanded.has(name);
      const status = server.state === "offline" ? "error" : server.state;
      head.append(el("i", undefined, "server-dot " + status), el("strong", name), el("small", status));
      row.append(head);
      for (const tool of Object.keys(server.tools)) row.append(el("div", tool, "tool-name"));
      if (server.error) row.append(el("div", server.error, "tool-name"));
      return row;
    });
    $("mcpList").replaceChildren(...rows);
    inspectorKey = key;
  } catch (err) {
    inspectorKey = null;
    $("mcpList").textContent = err.message;
    $("toolCount").textContent = "MCP · —";
    $("toolTotal").textContent = "Unavailable";
  }
}
refreshTools(); setInterval(refreshTools, 10000);

async function json(path, body) {
  const response = await fetch(path, body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  } : {});
  const data = await response.json();
  if (!response.ok) throw Error(data.error?.message || response.statusText);
  return data;
}

/* Reasoning effort: segmented control mirrors the hidden #effort select. */
function syncEffort(nextValue) {
  if (nextValue !== undefined) $("effort").value = nextValue;
  const current = $("effort").value || "high";
  const enabled = vision() && !pending && !switching;
  $("effort").disabled = !enabled;
  $("effortHint").textContent = vision() ? "" : "· Qwen4 only";
  for (const btn of $("effortSeg").querySelectorAll("button[data-effort]")) {
    const active = btn.dataset.effort === current;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
    btn.disabled = !enabled;
  }
}
$("effortSeg").onclick = e => {
  const btn = e.target.closest("button[data-effort]");
  if (!btn || btn.disabled) return;
  syncEffort(btn.dataset.effort);
};
$("effort").onchange = () => syncEffort();

/* Spec chips describe what the preset actually runs — read from /api/presets, never assumed. */
function presetTags(preset) {
  const kVal = $("k").value || String(preset.spec_k);
  const ctx = Math.round((preset.max_context_tokens || 16384) / 1024) + "K";
  const env = preset.python_bin?.split("/").at(-3) || ".venv";
  if (preset.case === "qwen4_pp") {
    const layout = preset.layout;
    return [layout, Number(kVal) > 0 ? "MTP K=" + kVal : "K=0", ctx, env];
  }
  if (preset.case === "qwen35_tp_ring") return ["TP2×PP3", kVal === "0" ? "Direct" : "Spec K=" + kVal, ctx, env];
  if (preset.case === "speculative") return ["PP6 + draft", kVal === "adaptive" ? "Adaptive K" : "K=" + kVal, ctx, env];
  return ["PP7 BF16", "Direct", ctx, env];
}

function updatePresetSpec(id) {
  const preset = state.presets?.[id || $("preset").value || state.active];
  $("presetSpec").replaceChildren(...(preset ? presetTags(preset).map(t => el("span", t)) : []));
}

function updateControls() {
  const loading = switching || state.state === "loading";
  const failed = !loading && state.state === "error";
  $("send").disabled = fileBusy || pending || !ready();
  $("send").hidden = pending;
  $("stop").hidden = !pending;
  $("attach").disabled = $("resetSandbox").disabled = fileBusy || pending;
  $("preset").disabled = pending || loading;
  $("clear").disabled = pending || fileBusy;
  if (loading) $("status").textContent = "Switching preset…";
  else if (ready()) $("status").textContent = "Ready" + (finite(state.switch_seconds) ? " · loaded in " + state.switch_seconds.toFixed(1) + "s" : "");
  else $("status").textContent = ({idle: "Idle", error: "Engine error"})[state.state] || "Connecting";
  $("status").title = state.runtime ? "Runtime " + state.runtime : "";
  $("status").classList.toggle("switching", loading);
  $("status").classList.toggle("ready", ready());
  $("status").classList.toggle("error", failed);
  $("attachImage").hidden = !vision();
  $("attachImage").disabled = pending || fileBusy || !ready();
  syncEffort();
  updatePresetSpec();
  updateLedger();
  showImages();
  for (const button of $("starters").children) button.disabled = !ready() || pending || fileBusy;
  const paired = ready() && state.active === "dense-27b-q8-tp-spec";
  $("warmLabel").hidden = !paired;
  $("warm").disabled = !paired;
}

function configurePreset(id) {
  const preset = state.presets?.[id];
  if (!preset) return;
  const depths = preset.case === "pp_overlap_bf16" || preset.engine_family === "qwen4" ? [preset.spec_k] : ["adaptive", 0, 1, 2, 3, 4, 5];
  $("k").replaceChildren(...depths.map(k => new Option(k === 0 ? "0 · Direct" : String(k), k)));
  $("k").value = String(preset.spec_k);
  $("warm").checked = preset.keepwarm_phase === "decode_only";
  if (preset.reasoning_effort) syncEffort(preset.reasoning_effort);
  updatePresetSpec(id);
}
$("k").onchange = () => updatePresetSpec();

function applyStatus(data) {
  const previous = state.state === "loading" ? state.target : state.active;
  state = data;
  const id = data.state === "loading" ? data.target : data.active || data.target || "";
  if (!$("preset").dataset.loaded) {
    $("preset").replaceChildren(...Object.keys(data.presets).map(key => new Option(modelLabel(key), key)));
    $("preset").dataset.loaded = "true";
  }
  $("preset").value = id;
  if (id !== previous) configurePreset(id);
  if (!pending && id !== previous && previous) lastTurn = null;
  if (!pending) inference(lastTurn);
  if (state.error) error(state.error);
  updateControls();
}

function refreshStatus() {
  if (!statusRequest) statusRequest = json("/api/presets").then(applyStatus)
    .catch(e => error(e.message)).finally(() => { statusRequest = null; });
  return statusRequest;
}

$("preset").onchange = async () => {
  const id = $("preset").value;
  switching = true;
  error(""); updateControls();
  try { applyStatus(await json("/api/presets/switch", {preset: id})); }
  catch (e) { error(e.message); await refreshStatus(); }
  finally { switching = false; updateControls(); }
};
$("warm").onchange = updateControls;

/* ---------- Cluster ledger ---------- */

function ensureLedger(names) {
  const current = [...ledgerRows.keys()];
  if (current.length === names.length && current.every((n, i) => n === names[i])) return;
  ledgerRows.clear();
  $("nodeLedger").replaceChildren(...names.map(name => {
    const row = el("div", undefined, "ledger-row");
    row.setAttribute("role", "listitem");
    row.dataset.name = name;
    const role = el("span", "", "ledger-role");
    const meter = el("span", undefined, "meter");
    const fill = el("i");
    meter.append(fill);
    const mem = el("span", "—", "ledger-mem");
    row.append(el("span", name, "ledger-node"), role, meter, mem);
    row.onclick = () => inspectNode(name);
    ledgerRows.set(name, {row, role, fill, mem});
    return row;
  }));
}

/* Swap that happened since the preset started, per node.
   Qwen4 ranks report swap_out relative to their own startup (WiredGuard baseline).
   Otherwise compare macOS swap usage against the first sample seen for this preset session.
   Historical OS swap from before Studio started never counts. */
function swapDelta(name, info) {
  const ranks = telemetry.current?.ranks || telemetry.last_request?.ranks;
  const rank = ranks?.[name];
  if (finite(info.swap_delta_bytes)) return info.swap_delta_bytes;
  if (rank && finite(rank.swap_out)) return Math.max(0, rank.swap_out);
  if (!finite(info.swap_used_bytes)) return 0;
  if (!(name in swapBaseline.nodes)) swapBaseline.nodes[name] = info.swap_used_bytes;
  return Math.max(0, info.swap_used_bytes - swapBaseline.nodes[name]);
}

function updateLedger() {
  const topo = telemetry.topology || {};
  const nodes = telemetry.nodes || {};
  const names = Object.keys(topo).length ? Object.keys(topo).sort() : defaultNodes;
  if (swapBaseline.session !== telemetry.session) { swapBaseline.session = telemetry.session; swapBaseline.nodes = {}; }
  ensureLedger(names);
  const pipe2 = vision() && state.presets?.[state.active]?.layout === "S1-Pipe2";
  let delta = 0, osSwap = 0, fresh = 0;
  for (const name of names) {
    const entry = ledgerRows.get(name);
    const info = nodes[name];
    entry.role.textContent = topo[name] || "";
    if (!info) {
      entry.row.className = "ledger-row is-stale";
      entry.fill.style.width = "0%";
      entry.mem.textContent = "—";
      entry.row.title = name + " · no telemetry sample in the last 5 s";
      continue;
    }
    fresh++;
    const nodeDelta = swapDelta(name, info);
    delta += nodeDelta;
    osSwap += finite(info.swap_used_bytes) ? info.swap_used_bytes : 0;
    const ceiling = finite(info.effective_wired_limit) && info.effective_wired_limit > 0 ? info.effective_wired_limit : WIRED_CEILING;
    const pct = finite(info.wired_bytes) ? Math.min(100, 100 * info.wired_bytes / ceiling) : 0;
    entry.fill.style.width = pct.toFixed(1) + "%";
    entry.mem.textContent = finite(info.wired_bytes) ? (info.wired_bytes / GiB).toFixed(2) + "G" : "—";
    entry.row.className = "ledger-row" + (nodeDelta > 0 ? " is-swap" : pipe2 && (name === "mini01" || name === "mini02") ? " is-ple" : "");
    entry.row.title = [
      name + (topo[name] ? " · " + topo[name] : ""),
      entry.mem.textContent.replace("G", " GiB") + " wired of " + (ceiling / GiB).toFixed(1) + " GiB ceiling",
      finite(info.available_bytes) ? (info.available_bytes / GiB).toFixed(1) + " GiB available" : null,
      "ΔSwap since preset start: " + fmtBytes(nodeDelta),
      "macOS swap in use (incl. before Studio): " + fmtBytes(info.swap_used_bytes)
    ].filter(Boolean).join("\n");
  }
  $("nodeLedger").classList.toggle("live", Boolean(telemetry.generating));
  $("live").textContent = names.length ? fresh + "/" + names.length : "—";
  $("live").classList.toggle("online", fresh === names.length && fresh > 0);
  const degraded = (telemetry.links || []).some(l => l.up === false);
  const swapText = fresh === names.length ? fmtBytes(delta) : "—";
  $("ledgerFoot").textContent = (degraded ? "TB4 ring degraded" : "TB4 ring") + " · ΔSwap " + swapText;
  $("ledgerFoot").classList.toggle("is-swap", delta > 0);
  $("ledgerFoot").title = "macOS swap in use across nodes (includes swap from before Studio started): " + fmtBytes(osSwap);
  setMetric("topSwap", "ΔSWAP", swapText);
  $("topSwap").classList.toggle("is-danger", delta > 0);
  $("topSwap").title = "Swap since preset start · macOS total in use: " + fmtBytes(osSwap);
}

function inspectNode(name) {
  selectedNode = name;
  const row = telemetry.nodes?.[name] || {};
  const gib = bytes => finite(bytes) ? (bytes / GiB).toFixed(1) : "—";
  $("memory").textContent = name + " · " + gib(row.available_bytes) + " GiB free / " + gib(row.wired_bytes) + " GiB wired";
}

function hardware(data) {
  telemetry = data;
  const rows = Object.values(data.nodes || {}), count = Object.keys(data.topology || {}).length;
  updateLedger();
  inspectNode(selectedNode);
  const complete = count > 0 && rows.length === count;
  function aggregate(key, mean) {
    if (!complete || !rows.every(r => finite(r[key]))) return null;
    return rows.reduce((sum, row) => sum + row[key], 0) / (mean ? count : 1);
  }
  $("watts").textContent = fmt(aggregate("gpu_w", false), 1);
  $("clock").textContent = fmt(aggregate("gpu_mhz", true));
}

ensureLedger(defaultNodes);

const feed = new EventSource("/api/telemetry/stream");
feed.onmessage = event => {
  const data = JSON.parse(event.data);
  hardware(data);
  if (!switching && (state.state !== data.state || state.active !== data.active)) refreshStatus();
};
feed.onerror = () => {
  telemetry = {...telemetry, nodes: {}, generating: false};
  $("watts").textContent = $("clock").textContent = "—";
  updateLedger();
};

/* ---------- Inference metrics ---------- */

const storageKey = "minimesh.studio.last-turn.v2";
let lastTurn = null;
try {
  lastTurn = JSON.parse(sessionStorage.getItem(storageKey));
  const writer = lastTurn?.metrics?.model_steps?.at(-1);
  if (writer?.phase === "writer") Object.assign(lastTurn.metrics, writer);
} catch { /* New session. */ }

function cacheLabel(m) {
  if (!m.cache_status) return "—";
  return (m.cache_status === "miss" ? "miss" : "hit") + " (" + (m.cached_tokens ?? 0).toLocaleString("en-US") + "/" + (m.prefilled_tokens ?? 0).toLocaleString("en-US") + ")";
}

function formatTurnStats(m, fallbackTokens = 0) {
  const parts = [];
  if (finite(m.active_k)) parts.push("K=" + m.active_k);
  if (finite(m.ttft_ms)) parts.push("TTFT " + (m.ttft_ms / 1000).toFixed(2) + "s");
  if (finite(m.running_tps)) parts.push(m.running_tps.toFixed(1) + " tok/s");
  const tok = finite(m.completion_tokens) ? m.completion_tokens : (fallbackTokens > 0 ? fallbackTokens : null);
  if (finite(tok) && tok > 0) parts.push(tok.toLocaleString("en-US") + " tok");
  return parts.join(" · ");
}

function inference(turn, generating = false) {
  const m = turn?.metrics || {};
  $("phase").textContent = generating ? "Generating" : "Last turn";
  const capacity = m.max_context_tokens ?? state.presets?.[state.active]?.max_context_tokens;
  const used = finite(m.context_used_tokens) ? m.context_used_tokens.toLocaleString("en-US") : turn ? "—" : "0";
  setMetric("context", "CTX", used + " / " + (capacity?.toLocaleString("en-US") ?? "—"));
  setMetric("ttft", "TTFT", finite(m.ttft_ms) ? (m.ttft_ms / 1000).toFixed(2) + " s" : "—");
  setMetric("tps", "TOK/S", finite(m.running_tps) ? m.running_tps.toFixed(2) : "—");
  setMetric("prefill", "L1", m.cache_status ? (m.cache_status === "miss" ? "miss" : "hit") : "—");
  $("prefill").title = "Resident KV prefix cache · " + cacheLabel(m);
  $("acceptance").textContent = finite(m.acceptance_rate) ? Math.round(100 * m.acceptance_rate) + "%" : "—";
  const samples = turn?.samples || [], max = Math.max(1, ...samples);
  const points = samples.map((v, i) => (2 + i * 102 / Math.max(1, samples.length - 1)) + "," + (34 - 31 * v / max));
  $("spark").firstElementChild.setAttribute("points", points.join(" "));
}

function renderResponse(reply) {
  const tokens = $("provenance").checked ? reply.tokens : null;
  reply.body.replaceChildren(markdown(reply.text, tokens));
}
$("provenance").onchange = () => {
  $("legend").hidden = !$("provenance").checked;
  responses.forEach(renderResponse);
};

function message(index, speaker, metaText = "", isUser = false) {
  const box = el("article", undefined, "message" + (isUser ? " is-user" : ""));
  const head = el("header", undefined, "turn-head");
  const role = el("div", undefined, "speaker");
  role.append(el("span", speaker), el("span", index, "turn-index"));
  const meta = el("div", metaText, "turn-meta");
  head.append(role, meta);
  box.append(head);
  $("messages").append(box);
  return {box, meta};
}

function resizePrompt() {
  const input = $("prompt");
  input.style.height = "auto";
  input.style.height = Math.min(200, input.scrollHeight) + "px";
}
$("prompt").oninput = resizePrompt;
$("prompt").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
};

const settings = $("settings");
$("limit").oninvalid = () => { setRailOpen(true); settings.open = true; };
settings.ontoggle = () => { if (settings.open) refreshTools(); };
settings.onkeydown = e => {
  if (e.key === "Escape") { settings.open = false; settings.querySelector("summary").focus(); }
};

$("stop").onclick = () => { if (activeAbort) activeAbort.abort(); };

$("clear").onclick = () => {
  const old = sessionPath();
  sid = newId(); files = []; sessionActive = false; showFiles();
  json(old + "/reset", {}).catch(err => error("Previous session reset: " + err.message));
  history = []; images = []; showImages(); responses = []; lastTurn = null; turnCount = 0;
  sessionStorage.removeItem(storageKey);
  $("messages").replaceChildren(); $("welcome").hidden = false;
  $("prompt").value = ""; resizePrompt(); inference(null); error(""); $("prompt").focus();
  if (narrowMedia.matches) setRailOpen(false);
};
$("starters").onclick = e => {
  const button = e.target.closest("button[data-demo]");
  if (!button || !ready() || pending) return;
  $("agent").checked = true;
  if ($("composer").reportValidity()) sendTurn(demos[button.dataset.demo], button.querySelector("strong").textContent);
};

async function stream(body, signal, onEvent) {
  const response = await fetch("/v1/chat/completions", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body), signal
  });
  if (!response.ok) throw Error((await response.json()).error?.message || response.statusText);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", complete = false;
  try {
    while (!complete) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += value;
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const lines = buffer.slice(0, cut).split("\n");
        buffer = buffer.slice(cut + 2);
        const data = lines.find(line => line.startsWith("data: "))?.slice(6);
        if (!data) continue;
        if (data === "[DONE]") { complete = true; break; }
        const obj = JSON.parse(data);
        if (obj.error) throw Error(obj.error.message);
        onEvent(lines.includes("event: agent_step"), obj);
      }
    }
    if (!complete) throw Error("Stream ended before completion.");
  } finally { reader.releaseLock(); }
}

$("composer").onsubmit = e => {
  e.preventDefault();
  const prompt = $("prompt").value.trim();
  sendTurn(prompt, prompt);
};

async function sendTurn(prompt, displayText) {
  const staged = vision() ? [...images] : [];
  if (fileBusy || pending || !ready() || (!prompt && !staged.length)) return;
  const model = state.active, depth = $("k").value, useAgent = $("agent").checked;
  const names = files.filter(f => f.staged).map(f => f.filename);
  const content = staged.length ? [{type: "text", text: prompt},
    ...staged.map(({url}) => ({type: "image_url", image_url: {url}}))] : prompt;
  const previous = [...history, {role: "user", content, ...(names.length ? {attachments: names} : {})}];
  const messages = vision() ? previous : previous.map(m => Array.isArray(m.content) ?
    {...m, content: m.content.filter(p => p.type === "text").map(p => p.text).join("")} : m);
  const body = {
    model,
    messages,
    ...(vision() ? {reasoning_effort: $("effort").value} : {}),
    stream: true,
    temperature: 0,
    max_tokens: Number($("limit").value),
    minimesh: {
      session_id: sid,
      agent_mode: useAgent,
      include_provenance: true,
      spec_k: depth === "adaptive" ? depth : Number(depth),
      keepwarm_phase: !$("warm").disabled && $("warm").checked ? "decode_only" : "off"
    }
  };

  activeAbort = new AbortController();
  pending = true; updateControls(); showFiles(); error("");
  $("welcome").hidden = true; $("prompt").value = ""; resizePrompt();

  turnCount += 1;
  const idx = String(turnCount).padStart(2, "0");
  const userTurn = message(idx, "You", names.join(", "), true);
  if (staged.length) {
    const gallery = el("div", undefined, "turn-images");
    for (const item of staged) {
      const fig = el("figure", undefined, "mrope-frame");
      const img = el("img");
      img.src = item.url;
      img.alt = item.name;
      fig.append(img);
      gallery.append(fig);
    }
    userTurn.box.append(gallery);
  }
  if (displayText) userTurn.box.append(el("div", displayText, "usertext"));

  const answerTurn = message(idx, modelLabel(model));
  const activity = activityLog();
  const reply = {body: el("div", undefined, "reply-body"), tokens: [], text: "", reasoning: ""};
  const thoughts = el("details", undefined, "thoughts");
  const thoughtSummary = el("summary");
  const thoughtCount = el("span", "", "thought-count");
  thoughtSummary.append(el("span", "Reasoning"), thoughtCount);
  const thoughtText = el("div");
  thoughts.hidden = true;
  thoughts.append(thoughtSummary, thoughtText);
  answerTurn.box.append(activity.root, activity.plots, thoughts, reply.body);
  responses.push(reply);

  const turn = {metrics: {}, samples: []};
  const area = $("conversation");
  let frame = 0, visibleTokens = 0, reasoningTokens = 0;

  function draw() {
    frame = 0;
    const follow = area.scrollHeight - area.scrollTop - area.clientHeight < 100;
    thoughts.hidden = !reply.reasoning;
    if (reply.reasoning) {
      const count = finite(turn.metrics.reasoning_tokens) ? turn.metrics.reasoning_tokens : reasoningTokens;
      thoughtCount.textContent = count > 0 ? count.toLocaleString("en-US") + " tok" : "";
      thoughtText.textContent = reply.reasoning;
    }
    renderResponse(reply);
    answerTurn.meta.textContent = formatTurnStats(turn.metrics, visibleTokens + reasoningTokens);
    inference(turn, pending);
    if (follow) area.scrollTop = area.scrollHeight;
  }

  area.scrollTop = area.scrollHeight;
  inference(turn, true);

  try {
    await stream(body, activeAbort.signal, (step, obj) => {
      if (step) {
        if (obj.kind === "tool_result" && obj.name === "run_python") {
          sessionActive = true;
          showFiles();
        }
        activity.step(obj);
      } else {
        const choice = obj.choices?.[0], piece = choice?.delta?.content, meta = obj.minimesh || {};
        if (choice?.delta?.reasoning_content) {
          reply.reasoning += choice.delta.reasoning_content;
          if (Number.isInteger(meta.token_id)) reasoningTokens++;
          turn.metrics = {...turn.metrics, ...meta};
        }
        if (piece !== undefined) {
          reply.text += piece;
          reply.tokens.push([piece, meta]);
          if (Number.isInteger(meta.token_id)) visibleTokens++;
          turn.metrics = {...meta, completion_tokens: useAgent ? undefined : visibleTokens + reasoningTokens};
          if (meta.draft_step === 1 && finite(meta.round_tps)) {
            turn.samples.push(meta.round_tps);
            if (turn.samples.length > 64) turn.samples.shift();
          }
        }
        if (choice?.finish_reason) turn.metrics = {...meta};
      }
      if (!frame) frame = requestAnimationFrame(draw);
    });
    answerTurn.meta.textContent = formatTurnStats(turn.metrics, visibleTokens + reasoningTokens);
    history = [...previous, {role: "assistant", content: reply.text,
      ...(reply.reasoning ? {reasoning_content: reply.reasoning} : {})}];
    if (staged.length) images = [];
    files.forEach(f => { f.staged = false; });
    lastTurn = turn;
    sessionStorage.setItem(storageKey, JSON.stringify(turn));
  } catch (err) {
    activity.interrupt();
    if (err.name === "AbortError") {
      const partial = formatTurnStats(turn.metrics, visibleTokens + reasoningTokens);
      answerTurn.meta.textContent = [partial, "stopped"].filter(Boolean).join(" · ");
      refreshStatus();
    } else {
      error(err.message);
      $("prompt").value = prompt; resizePrompt();
    }
  } finally {
    activeAbort = null;
    if (frame) cancelAnimationFrame(frame);
    pending = false; showFiles(); draw(); inference(lastTurn || turn); updateControls(); $("prompt").focus();
  }
}

inference(lastTurn);
refreshStatus();
