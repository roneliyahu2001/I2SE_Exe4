// Ex4 Race Control — zero-build vanilla JS client
const $ = (id) => document.getElementById(id);
let state = null;
let view = "overlay";

const NOFRAME_HINT = {
  live: "Press <b>Start Live Feed</b> to see the physical car's camera",
  sim: "Press <b>Start Autonomous Race</b> to run the FPV simulator",
  video: "Press <b>Start Autonomous Race</b> to replay the FPV video",
};

async function api(path, method = "GET", body = undefined) {
  const res = await fetch(path, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : {},
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

function msg(text, isErr = false) {
  const el = $("msg");
  el.textContent = text || "";
  el.className = "msg" + (isErr ? " err" : "");
}

// Live stream: WebSocket with exactly ONE frame in flight. The next frame is requested only
// after the previous one is decoded and on screen, and the server always answers with the
// NEWEST frame, so a slow phone / Wi-Fi link skips frames instead of building seconds of lag.
// Falls back to MJPEG if WebSockets are unavailable.
let ws = null, wsView = null, wsUrl = null, wsFails = 0;

function setStream() {
  const img = $("stream");
  if (!("WebSocket" in window) || wsFails >= 3) {
    if (ws) { try { ws.close(); } catch (_) {} ws = null; }
    img.src = `/stream.mjpg?view=${view}&t=${Date.now()}`;
    return;
  }
  if (ws && ws.readyState <= 1 && wsView === view) return;
  if (ws) { try { ws.onclose = null; ws.close(); } catch (_) {} }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const sock = new WebSocket(`${proto}://${location.host}/ws/stream?view=${view}`);
  sock.binaryType = "blob";
  ws = sock; wsView = view;
  let gotFrame = false;
  sock.onopen = () => sock.send("next");
  sock.onmessage = (ev) => {
    if (typeof ev.data === "string") { if (sock === ws) sock.send("next"); return; }
    gotFrame = true; wsFails = 0;
    const url = URL.createObjectURL(ev.data);
    img.onload = img.onerror = () => {
      URL.revokeObjectURL(url);
      if (sock === ws && sock.readyState === 1) sock.send("next");  // ACK -> next newest frame
    };
    if (wsUrl) URL.revokeObjectURL(wsUrl);
    wsUrl = url;
    img.src = url;
  };
  sock.onclose = () => {
    if (sock !== ws) return;
    ws = null;
    if (!gotFrame) wsFails += 1;
    setTimeout(setStream, 600);  // reconnect (server restart, Wi-Fi blip)
  };
}

function fill(select, items, current) {
  select.innerHTML = "";
  for (const it of items) {
    const o = document.createElement("option");
    o.value = it; o.textContent = it.split("/").pop();
    if (it === current) o.selected = true;
    select.appendChild(o);
  }
}

async function loadOptions() {
  const opts = await api("/api/options");
  const st = await api("/api/status");
  fill($("videoSel"), opts.videos, st.video);
  fill($("trackSel"), opts.tracks, st.track);
  $("themeSel").value = st.theme || "";
  $("mockChk").checked = !!st.mock;
  const cal = st.calibration;
  for (const k of Object.keys(cal)) {
    const el = $("cal_" + k);
    if (!el) continue;
    if (el.type === "checkbox") el.checked = !!cal[k]; else el.value = cal[k];
  }
  $("trimOut").textContent = Number(cal.steering_trim).toFixed(1);
}

function setCarLine(ok, text) {
  $("carDot").className = "dot" + (ok === true ? " good" : ok === false ? " bad" : "");
  $("carStatus").innerHTML = text;
}

function render(st) {
  state = st;
  const t = st.telemetry;
  const live = st.mode === "live";

  // telemetry
  $("wheel").textContent = Number(t.wheel).toFixed(1);
  $("speed").textContent = Number(t.speed).toFixed(1);
  $("wheelDot").style.left = `${t.wheel}%`;
  $("wheelDir").textContent = t.wheel < 48 ? "LEFT" : t.wheel > 52 ? "RIGHT" : "STRAIGHT";
  $("speedBar").style.width = `${t.speed}%`;
  $("timer").textContent = `${Number(t.elapsed).toFixed(1)} s`;
  $("laps").textContent = t.laps;
  $("fps").textContent = Math.round(t.fps);
  const c = Math.round(t.confidence * 100);
  $("conf").textContent = `${c}%`;
  $("conf").className = "v " + (c >= 55 ? "good" : c >= 25 ? "warn" : "bad");

  // mode-dependent visibility
  for (const b of document.querySelectorAll("#modeSeg button")) b.classList.toggle("active", b.dataset.mode === st.mode);
  for (const d of document.querySelectorAll(".mode-only")) d.classList.toggle("hidden", !d.dataset.for.split(" ").includes(st.mode));
  for (const d of document.querySelectorAll(".mode-opts")) d.classList.toggle("show", d.dataset.for.split(" ").includes(st.mode));

  // buttons
  const busy = st.running || st.estop_latched;
  $("start").disabled = (st.running && !st.manual_active) || st.estop_latched;
  $("stop").disabled = !st.running || st.manual_active;
  $("manualStart").disabled = busy;
  $("manualStop").disabled = !st.manual_active;
  $("dpad").classList.toggle("disabled", !st.manual_active);
  const mb = $("manualBadge");
  mb.textContent = st.manual_active ? (st.car && st.car.live_is_mock ? "LIVE · MOCK" : "LIVE · CAR") : "OFF";
  mb.className = "pill " + (st.manual_active ? "good" : "");

  $("estopBanner").classList.toggle("hidden", !st.estop_latched);
  const nf = $("noframe");
  nf.innerHTML = `<span>${NOFRAME_HINT[st.mode] || ""}</span>`;
  nf.classList.toggle("hidden", t.frame > 0 || st.running);
  $("streamChip").textContent = `${st.manual_active ? "MANUAL" : st.running ? "AUTO" : "IDLE"} · ${view === "overlay" ? "VISION" : "RAW"}`;

  const conn = $("conn");
  conn.textContent = st.estop_latched ? "E-STOP"
    : st.manual_active ? (st.car && st.car.live_is_mock ? "MANUAL · MOCK" : "MANUAL · CAR")
    : st.running ? `AUTO · ${st.mode.toUpperCase()}` : "IDLE";
  conn.className = "pill " + (st.estop_latched ? "bad" : st.running ? "good" : "");

  const ipEl = $("carIp");
  if (st.car && ipEl) ipEl.textContent = st.car.ip;
  const hw = st.hardware;
  $("hwStatus").textContent = hw
    ? `${hw.mock ? "MOCK" : "CAR"} · pkts=${hw.packets_sent} · watchdog=${hw.watchdog_tripped ? "TRIPPED" : "ok"} · last=[${hw.last_packet_hex}]`
    : "Adapter idle";
  if (live && st.manual_active && hw) {
    setCarLine(true, hw.mock ? "Mock hardware connected (bench mode)" :
      `Connected to car at <b>${st.car.ip}</b> · ${hw.packets_sent} packets sent`);
  }

  if (st.last_error) msg(st.last_error, true);
  else if (!st.running && st.last_summary) {
    const s = st.last_summary;
    msg(`Finished: ${s.frames} frames · ${s.processing_fps} FPS · valid ${s.valid_rate}% · laps ${s.laps} · violations ${s.violations}` +
        (s.recording ? ` · saved ${s.recording}` : ""));
  }
}

async function poll() {
  try { render(await api("/api/status")); }
  catch (e) { $("conn").textContent = "OFFLINE"; $("conn").className = "pill bad"; }
}

async function checkCar() {
  setCarLine(null, `Checking car at <b>${state && state.car ? state.car.ip : "…"}</b>…`);
  try {
    const r = await api("/api/car/check");
    setCarLine(r.reachable, r.message);
    return r.reachable;
  } catch (e) { setCarLine(false, e.message); return false; }
}

async function loadRecordings() {
  const list = await api("/api/recordings");
  const ul = $("recList");
  ul.innerHTML = list.length ? "" : "<li>No recordings yet</li>";
  for (const r of list) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${r.name}<br><small>${r.frames} frames · ${r.size_mb} MB</small></span>` +
      `<a href="/api/recordings/${encodeURIComponent(r.name)}/zip" download>⬇ ZIP</a>`;
    ul.appendChild(li);
  }
}

function calPayload() {
  return {
    polarity_mode: $("cal_polarity_mode").value,
    invert_steering: $("cal_invert_steering").checked,
    steering_trim: parseFloat($("cal_steering_trim").value),
    throttle_min_move_byte: parseInt($("cal_throttle_min_move_byte").value, 10),
    throttle_max_byte: parseInt($("cal_throttle_max_byte").value, 10),
  };
}

async function changeMode(mode) {
  try {
    await api("/api/mode", "POST", {
      mode,
      video: $("videoSel").value || null,
      track: $("trackSel").value || null,
      theme: $("themeSel").value,
      mock: $("mockChk").checked,
    });
    msg("");
    await poll();
    if (mode === "live" && !$("mockChk").checked) checkCar();
  } catch (e) { msg(e.message, true); }
}

// ---- race controls ----
$("estop").addEventListener("click", async () => {
  activeKeys.clear(); syncPadHighlights();
  try { render(await api("/api/estop", "POST")); msg("E-STOP sent (10× stop burst)", true); }
  catch (e) { msg(e.message, true); }
});
$("clearEstop").addEventListener("click", async () => { render(await api("/api/estop/clear", "POST")); msg("E-STOP cleared"); });
$("start").addEventListener("click", async () => {
  try {
    if (state && state.manual_active) {
      activeKeys.clear(); syncPadHighlights();
      await api("/api/manual/stop", "POST");  // hand the car from manual to autonomous
    }
    if (state) await changeMode(state.mode);
    await api("/api/race/start", "POST", {
      duration: parseFloat($("duration").value) || 60,
      record: $("record").checked,
    });
    msg("Autonomous race started"); setStream(); poll();
  } catch (e) { msg(e.message, true); }
});
$("stop").addEventListener("click", async () => { try { render(await api("/api/race/stop", "POST")); loadRecordings(); } catch (e) { msg(e.message, true); } });

for (const b of document.querySelectorAll("#modeSeg button")) b.addEventListener("click", () => changeMode(b.dataset.mode));
for (const id of ["videoSel", "trackSel", "themeSel", "mockChk"]) $(id).addEventListener("change", () => state && changeMode(state.mode));
for (const b of document.querySelectorAll("#viewSeg button")) b.addEventListener("click", () => {
  view = b.dataset.view;
  for (const x of document.querySelectorAll("#viewSeg button")) x.classList.toggle("active", x === b);
  setStream();
});

// ---- calibration ----
$("cal_steering_trim").addEventListener("input", (e) => { $("trimOut").textContent = Number(e.target.value).toFixed(1); });
$("applyCal").addEventListener("click", async () => {
  try { await api("/api/calibration", "POST", calPayload()); msg("Calibration applied"); } catch (e) { msg(e.message, true); }
});
$("saveCal").addEventListener("click", async () => {
  try { await api("/api/calibration", "POST", calPayload()); const r = await api("/api/config/save", "POST"); msg(`Saved to ${r.path.split(/[\\/]/).slice(-2).join("/")}`); }
  catch (e) { msg(e.message, true); }
});
for (const b of document.querySelectorAll("[data-pulse]")) b.addEventListener("click", async () => {
  try {
    await api("/api/calibration", "POST", calPayload());
    const hw = await api(`/api/pulse/${b.dataset.pulse}`, "POST");
    msg(`Pulse ${b.dataset.pulse} sent (${hw.mock ? "mock" : "car"}) · [${hw.last_packet_hex}]`);
  } catch (e) { msg(e.message, true); }
});
$("refreshRec").addEventListener("click", loadRecordings);
$("recDetails").addEventListener("toggle", (e) => { if (e.target.open) loadRecordings(); });

// ---- physical car: live feed + manual drive ----
const activeKeys = new Set();
let lastManualSent = "";

function computeManualCmd() {
  const speedPct = parseFloat($("manualSpeed").value) || 55;
  let wheel = 50.0;
  if (activeKeys.has("a") && !activeKeys.has("d")) wheel = 12.0;
  else if (activeKeys.has("d") && !activeKeys.has("a")) wheel = 88.0;
  let speed = 0.0;
  let reverse = false;
  if (activeKeys.has("w") && !activeKeys.has("s")) speed = speedPct;
  else if (activeKeys.has("s") && !activeKeys.has("w")) { speed = speedPct; reverse = true; }
  return { wheel, speed, reverse };
}

function syncPadHighlights() {
  for (const btn of document.querySelectorAll("#dpad .pad-btn")) btn.classList.toggle("pressed", activeKeys.has(btn.dataset.key));
}

async function sendManualState(force = false) {
  if (!state || !state.manual_active) return;
  const cmd = computeManualCmd();
  const sig = `${cmd.wheel}|${cmd.speed}|${cmd.reverse}`;
  if (!force && sig === lastManualSent) return;
  lastManualSent = sig;
  try { await api("/api/manual/control", "POST", cmd); }
  catch (e) { msg(e.message, true); }
}

$("carCheck").addEventListener("click", checkCar);
$("manualSpeed").addEventListener("input", (e) => {
  $("manualSpeedOut").textContent = e.target.value;
  if (activeKeys.size > 0) sendManualState(true);
});
$("manualStart").addEventListener("click", async () => {
  try {
    msg($("mockChk").checked ? "Starting mock live feed…" : "Connecting to the car…");
    render(await api("/api/manual/start", "POST"));
    msg("Live feed active — check the yellow centerline, then drive with WASD / arrows or the D-pad");
    setStream();
  } catch (e) {
    msg(e.message, true);
    if (!$("mockChk").checked) setCarLine(false, e.message);
  }
});
$("manualStop").addEventListener("click", async () => {
  activeKeys.clear(); syncPadHighlights(); lastManualSent = "";
  try { render(await api("/api/manual/stop", "POST")); msg("Live feed stopped"); }
  catch (e) { msg(e.message, true); }
});

for (const btn of document.querySelectorAll("#dpad .pad-btn")) {
  const k = btn.dataset.key;
  const press = (ev) => {
    ev.preventDefault();
    if (k === "stop") activeKeys.clear(); else activeKeys.add(k);
    syncPadHighlights();
    sendManualState(true);
  };
  const release = (ev) => {
    ev.preventDefault();
    if (k === "stop" || !activeKeys.has(k)) return;
    activeKeys.delete(k);
    syncPadHighlights();
    sendManualState(true);
  };
  btn.addEventListener("pointerdown", press);
  btn.addEventListener("pointerup", release);
  btn.addEventListener("pointerleave", release);
  btn.addEventListener("pointercancel", release);
}

const keyMap = { w: "w", arrowup: "w", s: "s", arrowdown: "s", a: "a", arrowleft: "a", d: "d", arrowright: "d" };

window.addEventListener("keydown", (e) => {
  if (!state || !state.manual_active) return;
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  const lk = e.key.toLowerCase();
  if (lk === " " || lk === "x") {
    e.preventDefault(); activeKeys.clear(); syncPadHighlights(); sendManualState(true); return;
  }
  if (lk === "c") {
    e.preventDefault(); activeKeys.delete("a"); activeKeys.delete("d"); syncPadHighlights(); sendManualState(true); return;
  }
  const mapped = keyMap[lk];
  if (mapped) {
    e.preventDefault();
    if (!activeKeys.has(mapped)) { activeKeys.add(mapped); syncPadHighlights(); sendManualState(true); }
  }
});
window.addEventListener("keyup", (e) => {
  const mapped = keyMap[e.key.toLowerCase()];
  if (mapped && activeKeys.has(mapped)) { activeKeys.delete(mapped); syncPadHighlights(); sendManualState(true); }
});
window.addEventListener("blur", () => {
  if (activeKeys.size > 0) { activeKeys.clear(); syncPadHighlights(); sendManualState(true); }
});

loadOptions()
  .then(poll)
  .then(() => { if (state && state.mode === "live" && !state.mock) checkCar(); })
  .catch((e) => msg(e.message, true));
setStream();
setInterval(poll, 250);
