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
// after the previous one is decoded and drawn, and the server always answers with the NEWEST
// frame, so a slow phone / Wi-Fi link skips frames instead of building seconds of lag.
// Frames are decoded off the main thread with createImageBitmap() and drawn straight onto a
// <canvas>: no <img> src swap, no object-URL churn / GC pauses, no layout reflow per frame.
// Falls back to an <img> (object URL, then MJPEG) when canvas/ImageBitmap/WebSocket are missing.
const CAN_BITMAP = typeof createImageBitmap === "function" && !!document.createElement("canvas").getContext;

function makeStreamPlayer({ canvas, img, viewFn, onFrame, mjpeg = true }) {
  let ws = null, wsView = null, objUrl = null, fails = 0, enabled = true, retry = null;
  const ctx = canvas ? canvas.getContext("2d", { alpha: false, desynchronized: true }) : null;
  const useCanvas = CAN_BITMAP && !!ctx;
  if (canvas) canvas.hidden = !useCanvas;
  if (img) img.hidden = useCanvas;

  function draw(blob, done) {
    if (useCanvas) {
      createImageBitmap(blob).then((bmp) => {
        if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
          canvas.width = bmp.width; canvas.height = bmp.height;  // resize only when it changes
        }
        ctx.drawImage(bmp, 0, 0);
        bmp.close && bmp.close();
        done();
      }, done);
      return;
    }
    const url = URL.createObjectURL(blob);
    img.onload = img.onerror = () => { URL.revokeObjectURL(url); done(); };
    if (objUrl) URL.revokeObjectURL(objUrl);
    objUrl = url;
    img.src = url;
  }

  function close() {
    if (retry) { clearTimeout(retry); retry = null; }
    if (ws) { try { ws.onclose = null; ws.close(); } catch (_) {} ws = null; }
  }

  function connect() {
    if (!enabled) { close(); return; }
    const view = viewFn();
    if (!("WebSocket" in window) || fails >= 3) {
      close();
      if (mjpeg && img) { img.hidden = false; if (canvas) canvas.hidden = true;
        img.src = `/stream.mjpg?view=${view}&t=${Date.now()}`; }
      return;
    }
    if (ws && ws.readyState <= 1 && wsView === view) return;
    close();
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const sock = new WebSocket(`${proto}://${location.host}/ws/stream?view=${view}`);
    sock.binaryType = "blob";
    ws = sock; wsView = view;
    let gotFrame = false;
    const ack = () => { if (sock === ws && sock.readyState === 1) sock.send("next"); };
    sock.onopen = () => sock.send("next");
    sock.onmessage = (ev) => {
      if (typeof ev.data === "string") { ack(); return; }
      gotFrame = true; fails = 0;
      draw(ev.data, () => { if (onFrame) onFrame(); ack(); });  // ACK -> next newest frame
    };
    sock.onclose = () => {
      if (sock !== ws) return;
      ws = null;
      if (!gotFrame) fails += 1;
      if (enabled) retry = setTimeout(connect, 600);  // reconnect (server restart, Wi-Fi blip)
    };
  }

  return {
    connect,
    setEnabled(on) { enabled = !!on; if (enabled) connect(); else { close(); if (img) img.removeAttribute("src"); } },
    get enabled() { return enabled; },
  };
}

const mainPlayer = makeStreamPlayer({ canvas: $("streamCanvas"), img: $("stream"), viewFn: () => view });
function setStream() { mainPlayer.connect(); }

function fill(select, items, current, labels = {}) {
  select.innerHTML = "";
  for (const it of items) {
    const o = document.createElement("option");
    o.value = it; o.textContent = labels[it] || it.split("/").pop();
    if (it === current) o.selected = true;
    select.appendChild(o);
  }
}

async function loadOptions() {
  const opts = await api("/api/options");
  const st = await api("/api/status");
  fill($("videoSel"), opts.videos, st.video, opts.video_labels);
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
  $("roiChk").checked = cal.show_roi_frame !== false;
  if (st.throttle_range) showThrottle(st.throttle_range);
  if (cal.manual_power_pct != null) { $("manualSpeed").value = cal.manual_power_pct; showManualPower(); }
}

// ---- CV debug mini-screen: off = socket closed and nothing rendered on the server ----
const cvPlayer = makeStreamPlayer({ canvas: $("cvCanvas"), img: $("cvImg"), viewFn: () => "cv_debug" });
$("cvChk").addEventListener("change", (e) => {
  $("cvWrap").hidden = !e.target.checked;
  cvPlayer.setEnabled(e.target.checked);
});

// ---- speed: % of motor power, 0 % = stop byte 0x80, 100 % = 0xFF ----
const powerOf = (b) => ((b - 128) / 127) * 100;
const byteOf = (p) => Math.round(128 + (p / 100) * 127);
const powerLabel = (b) => `${Math.round(powerOf(b))}% · 0x${b.toString(16).toUpperCase()}`;

// autonomous: one window, min = tightest corners, max = straights (live, also mid-race)
let thrTimer = null;
let thrPending = null;  // the user's latest values until the server confirms them (status refreshes wait)
function showThrottle(t, confirmed = false) {
  if (thrPending && !confirmed) return;
  $("spdMin").value = t.min_byte; $("spdMax").value = t.max_byte;
  $("spdMinOut").textContent = powerLabel(t.min_byte);
  $("spdMaxOut").textContent = powerLabel(t.max_byte);
}
function sendThrottle(lo, hi) {
  thrPending = { min_byte: lo, max_byte: hi };
  clearTimeout(thrTimer);  // one request per ~80 ms while dragging
  thrTimer = setTimeout(async () => {
    const sent = thrPending;
    try {
      const t = await api("/api/throttle", "POST", sent);
      if (thrPending === sent) { thrPending = null; showThrottle(t, true); }
    } catch (e) { thrPending = null; msg(e.message, true); }
  }, 80);
}
function onThrottleInput(moved) {
  let lo = +$("spdMin").value, hi = +$("spdMax").value;
  if (lo > hi) { if (moved === "min") hi = lo; else lo = hi; }  // min never above max
  $("spdMin").value = lo; $("spdMax").value = hi;
  $("spdMinOut").textContent = powerLabel(lo); $("spdMaxOut").textContent = powerLabel(hi);
  sendThrottle(lo, hi);
}
$("spdMin").addEventListener("input", () => onThrottleInput("min"));
$("spdMax").addEventListener("input", () => onThrottleInput("max"));
function nudgeMax(step) {
  $("spdMax").value = Math.min(255, Math.max(+$("spdMin").value, +$("spdMax").value + step));
  onThrottleInput("max");
}
$("roiChk").addEventListener("change", async (e) => {
  try { await api("/api/view/roi", "POST", { show: e.target.checked }); } catch (err) { msg(err.message, true); }
});

function setCarLine(ok, text) {
  $("carDot").className = "dot" + (ok === true ? " good" : ok === false ? " bad" : "");
  $("carStatus").innerHTML = text;
}

// ---- right sidebar: live telemetry (pushed at ~15 Hz over /ws/telemetry) ----
const GAUGE_R = 48, GAUGE_C = 2 * Math.PI * GAUGE_R, GAUGE_SPAN = 0.75 * GAUGE_C;  // 270-degree arc
$("speedArc").style.strokeDasharray = `0 ${GAUGE_C}`;
document.querySelector(".gauge-bg").style.strokeDasharray = `${GAUGE_SPAN} ${GAUGE_C}`;
const fmt = (v, d = 1, none = "--") => (v === null || v === undefined || Number.isNaN(Number(v))) ? none : Number(v).toFixed(d);
function pill(id, text, cls) { const el = $(id); el.textContent = text; el.className = "pill" + (cls ? " " + cls : ""); }

function renderLive(lv) {
  if (!lv) return;
  // badges
  pill("bMode", lv.drive_mode, { "E-STOP": "bad", AUTONOMOUS: "good", MANUAL: "warn" }[lv.drive_mode] || "");
  pill("bDrive", lv.driving ? "DRIVE" : "STOPPED", lv.driving ? "good" : "");
  pill("bRec", lv.recording ? "● REC" : "REC IDLE", lv.recording ? "rec" : "");
  // metrics
  $("mTimer").innerHTML = `${fmt(lv.elapsed)} s <i>/ ${fmt(lv.duration)} s</i>`;
  $("mLaps").innerHTML = `${lv.laps} <i>(${lv.best_lap != null ? fmt(lv.best_lap) + " s" : "--"})</i>`;
  const lat = lv.pc_latency_ms;
  $("mFps").innerHTML = `${fmt(lv.fps)} <i>/ ${fmt(lat)} ms</i>`;
  $("mFps").className = "v " + (lat == null ? "" : lat <= 20 ? "good" : lat <= 40 ? "warn" : "bad");
  $("mLane").innerHTML = `${lv.lane_lock ? "LOCK" : "SEARCH"} · ${lv.violations} off <i>${lv.theme}</i>`;
  $("mLane").className = "v " + (lv.lane_lock ? "good" : lv.drive_mode === "IDLE" ? "" : "warn");
  const c = Math.round((lv.confidence || 0) * 100);
  pill("mConf", `CONF ${c}%`, c >= 55 ? "good" : c >= 25 ? "warn" : lv.drive_mode === "IDLE" ? "" : "bad");
  const diag = [];
  if (lv.backend) diag.push(`${lv.backend.toUpperCase()} decoder`);
  if (lv.vision_ms != null) diag.push(`vision ${fmt(lv.vision_ms)} ms`);
  if (lv.frame_age_ms != null) diag.push(`age ${fmt(lv.frame_age_ms, 0)} ms`);
  if (lv.buffer_lag_ms != null) diag.push(`lag ${fmt(lv.buffer_lag_ms, 0)} ms`);
  if (lv.skipped != null) diag.push(`skipped ${lv.skipped}`);
  if (lv.post_backlog) diag.push(`post q ${lv.post_backlog}`);
  $("mDiag").textContent = diag.join(" · ");
  $("powerWarn").classList.toggle("hidden", !(lv.power && lv.power.on_battery));
  // steering wheel: 0% = -135 deg, 50% = 0, 100% = +135 deg
  const w = Math.max(0, Math.min(100, Number(lv.wheel)));
  $("wheelRot").style.transform = `rotate(${((w - 50) / 50) * 135}deg)`;
  $("aWheel").textContent = `${w.toFixed(1)}%`;
  $("aWheelHex").textContent = lv.steer_hex || "";
  $("aWheelDir").textContent = w < 48 ? "LEFT" : w > 52 ? "RIGHT" : "STRAIGHT";
  // speed gauge
  const sp = Math.max(0, Math.min(100, Number(lv.speed)));
  const arc = $("speedArc");
  arc.style.strokeDasharray = `${(sp / 100) * GAUGE_SPAN} ${GAUGE_C}`;
  arc.style.stroke = sp > 85 ? "var(--red)" : sp > 60 ? "var(--yellow)" : "var(--green)";
  $("aSpeedNum").textContent = `${Math.round(sp)}%`;
  $("aSpeed").textContent = `${sp.toFixed(1)}%`;
  $("aSpeedHex").textContent = lv.throttle_hex || "";
}

let telWs = null, telFails = 0, telPoll = null;
function startTelemetry() {
  if (!("WebSocket" in window) || telFails >= 3) {
    if (!telPoll) telPoll = setInterval(async () => { try { renderLive(await api("/api/telemetry")); } catch (_) {} }, 100);
    return;
  }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const sock = new WebSocket(`${proto}://${location.host}/ws/telemetry?hz=15`);
  telWs = sock;
  let got = false;
  sock.onmessage = (ev) => { got = true; telFails = 0; try { renderLive(JSON.parse(ev.data)); } catch (_) {} };
  sock.onclose = () => { if (sock !== telWs) return; telWs = null; if (!got) telFails += 1; setTimeout(startTelemetry, 800); };
}

function render(st) {
  if (st.throttle_range) showThrottle(st.throttle_range);
  state = st;
  const t = st.telemetry;
  const live = st.mode === "live";
  if (!telWs || telWs.readyState !== 1) renderLive(st.live);

  // mode-dependent visibility
  for (const b of document.querySelectorAll("#modeSeg button")) b.classList.toggle("active", b.dataset.mode === st.mode);
  for (const d of document.querySelectorAll(".mode-only")) d.classList.toggle("hidden", !d.dataset.for.split(" ").includes(st.mode));
  for (const d of document.querySelectorAll(".mode-opts")) d.classList.toggle("show", d.dataset.for.split(" ").includes(st.mode));

  // buttons
  const busy = st.running || st.estop_latched;
  $("start").disabled = (st.running && !st.manual_active) || st.estop_latched;
  $("stop").disabled = !st.running || st.manual_active;
  $("manualStart").disabled = busy;
  renderPulse(st);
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
        (s.mean_pc_latency_ms ? ` · PC latency ${s.mean_pc_latency_ms} ms (p95 ${s.p95_pc_latency_ms})` : "") +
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
    theme: $("cal_theme").value,
    invert_steering: $("cal_invert_steering").checked,
    steering_trim: parseFloat($("cal_steering_trim").value),
    manual_power_pct: parseFloat($("manualSpeed").value),
    reverse_recovery_enabled: $("cal_reverse_recovery_enabled").checked,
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
async function triggerEstop() {
  activeKeys.clear(); syncPadHighlights();
  try { render(await api("/api/estop", "POST")); msg("E-STOP sent (10× stop burst)", true); }
  catch (e) { msg(e.message, true); }
}
$("estop").addEventListener("click", triggerEstop);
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

// ---- video replay: upload your own video (XMLHttpRequest, because fetch() cannot report progress) ----
function sendVideo(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/videos/upload?name=${encodeURIComponent(file.name)}`);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress((100 * e.loaded) / e.total); };
    xhr.onerror = () => reject(new Error("Upload failed: connection lost"));
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch (_) {}
      if (xhr.status === 200) resolve(body); else reject(new Error(body.detail || `Upload failed (${xhr.status})`));
    };
    xhr.send(file);
  });
}
function uploadMsg(text, isErr = false) {
  $("uploadMsg").textContent = text;
  $("uploadMsg").classList.toggle("err", isErr);
}
$("uploadBtn").addEventListener("click", () => $("uploadFile").click());
$("uploadFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";  // the same file can be chosen again
  if (!file) return;
  if (file.size > 500e6) { uploadMsg("The video is larger than 500 MB", true); return; }
  $("uploadBtn").disabled = true;
  $("uploadBar").hidden = false; $("uploadBar").value = 0;
  uploadMsg(`Uploading ${file.name}…`);
  try {
    const v = await sendVideo(file, (p) => {
      $("uploadBar").value = p;
      uploadMsg(p < 100 ? `Uploading ${file.name}… ${Math.round(p)}%` : "Checking the video…");
    });
    const opts = await api("/api/options");
    fill($("videoSel"), opts.videos, v.id, opts.video_labels);
    await changeMode("video");
    if (v.seconds > 0) $("duration").value = Math.max(5, Math.min(600, Math.ceil(v.seconds)));
    uploadMsg(`Ready: ${v.name} · ${v.width}×${v.height} · ${v.fps} FPS · ${v.seconds} s. Press Start to see the overlay.`);
  } catch (err) { uploadMsg(err.message, true); }
  $("uploadBtn").disabled = false;
  $("uploadBar").hidden = true;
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
// Test Left / Test Right / Gentle Forward: 1 s, then stop + centre. The answer stays next to the buttons.
const PULSES = {
  left: ["Front wheels fully left…", "The front wheels should have gone fully left and back. Other way round? Turn on Invert steering."],
  right: ["Front wheels fully right…", "The front wheels should have gone fully right and back. Other way round? Turn on Invert steering."],
  forward: ["Rolling forward…", "The car should have rolled straight. It drifted? Move the steering trim by 1-2. It only hummed? Raise the min speed."],
};
let pulseBusy = false, pulseShown = false;  // a result stays until the next state that blocks the buttons
function pulseBlocked(st) {
  if (st.estop_latched) return "E-STOP is latched: clear it to use these buttons.";
  if (st.mode !== "live") return "These buttons move the real car: select Live RC Car first.";
  if (st.running && !st.manual_active) return "Stop the race to use these buttons.";
  return "";
}
function pulseMsg(text, isErr = false) {
  $("pulseMsg").textContent = text;
  $("pulseMsg").classList.toggle("err", isErr);
}
function renderPulse(st) {
  const why = pulseBlocked(st);
  for (const b of document.querySelectorAll("[data-pulse]")) b.disabled = pulseBusy || !!why;
  if (why) { pulseMsg(why); pulseShown = false; }
  else if (!pulseBusy && !pulseShown) pulseMsg("1 second each. Left / Right only steer; Gentle Forward drives: put the car on a straight.");
}
for (const b of document.querySelectorAll("[data-pulse]")) b.addEventListener("click", async () => {
  if (pulseBusy) return;
  const [during, after] = PULSES[b.dataset.pulse];
  pulseBusy = pulseShown = true;
  renderPulse(state);
  pulseMsg("Contacting the car…");
  try {
    await api("/api/calibration", "POST", calPayload());
    const hw = await api(`/api/pulse/${b.dataset.pulse}`, "POST");
    pulseMsg(during);
    await new Promise((r) => setTimeout(r, 1000 * hw.duration_sec + 300));
    pulseMsg((hw.mock ? "Mock hardware, no real car moved. " : "") + after);
  } catch (e) { pulseMsg(e.message, true); }
  pulseBusy = false;
  renderPulse(state);
});
$("refreshRec").addEventListener("click", loadRecordings);
$("recDetails").addEventListener("toggle", (e) => { if (e.target.open) loadRecordings(); });

// ---- physical car: live feed + manual drive ----
const activeKeys = new Set();
let lastManualSent = "";

function computeManualCmd() {
  const speedPct = parseFloat($("manualSpeed").value) || 0;  // % of motor power
  let wheel = 50.0;
  if (activeKeys.has("a") && !activeKeys.has("d")) wheel = fullLock ? 0.0 : 12.0;
  else if (activeKeys.has("d") && !activeKeys.has("a")) wheel = fullLock ? 100.0 : 88.0;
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
function showManualPower() { $("manualSpeedOut").textContent = powerLabel(byteOf(+$("manualSpeed").value)); }
$("manualSpeed").addEventListener("input", () => {
  showManualPower();
  if (activeKeys.size > 0) sendManualState(true);
});
$("manualSpeed").addEventListener("change", async (e) => {  // remembered by the server (and by Save Config)
  try { await api("/api/calibration", "POST", { manual_power_pct: parseFloat(e.target.value) }); } catch (err) { msg(err.message, true); }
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

// Physical keys (event.code), not letters: they work the same with a Hebrew (or any other) keyboard layout.
const keyMap = {
  KeyW: "w", ArrowUp: "w", KeyS: "s", ArrowDown: "s", KeyA: "a", ArrowLeft: "a", KeyD: "d", ArrowRight: "d",
};
// (event.code is empty for some on-screen keyboards: the stop keys then still work by their name)
const keyCode = (e) => e.code || { " ": "Space", Escape: "Escape" }[e.key] || "";
const isStopKey = (e) => ["Space", "Escape"].includes(keyCode(e));
const FASTER = ["Equal", "NumpadAdd", "BracketRight"];
const SLOWER = ["Minus", "NumpadSubtract", "BracketLeft"];

function isTyping(e) {
  const t = e.target;
  const tag = (t && t.tagName) || "";
  if (tag === "SELECT" || tag === "TEXTAREA" || (t && t.isContentEditable)) return true;
  return tag === "INPUT" && !["range", "checkbox", "radio", "button"].includes(t.type);
}

// Global shortcuts: Space / Esc = E-STOP, +/- and ]/[ = drive speed (not while typing)
window.addEventListener("keydown", (e) => {
  if (isTyping(e) || e.repeat && isStopKey(e)) return;
  if (isStopKey(e)) { e.preventDefault(); triggerEstop(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (FASTER.includes(keyCode(e))) { e.preventDefault(); nudgeMax(2); return; }
  if (SLOWER.includes(keyCode(e))) { e.preventDefault(); nudgeMax(-2); }
});

let fullLock = false;  // Shift held: the whole steering range, as the autonomous driver uses it in a corner
function setFullLock(on) {
  if (fullLock === on) return;
  fullLock = on;
  if (activeKeys.size > 0) sendManualState(true);
}

window.addEventListener("keydown", (e) => {
  if (!state || !state.manual_active) return;
  if (isTyping(e)) return;
  setFullLock(!!e.shiftKey);
  const code = keyCode(e);
  if (code === "KeyX") {
    e.preventDefault(); activeKeys.clear(); syncPadHighlights(); sendManualState(true); return;
  }
  if (code === "KeyC") {
    e.preventDefault(); activeKeys.delete("a"); activeKeys.delete("d"); syncPadHighlights(); sendManualState(true); return;
  }
  const mapped = keyMap[code];
  if (mapped) {
    e.preventDefault();
    if (!activeKeys.has(mapped)) { activeKeys.add(mapped); syncPadHighlights(); sendManualState(true); }
  }
});
window.addEventListener("keyup", (e) => {
  setFullLock(!!e.shiftKey);
  const mapped = keyMap[keyCode(e)];
  if (mapped && activeKeys.has(mapped)) { activeKeys.delete(mapped); syncPadHighlights(); sendManualState(true); }
});
window.addEventListener("blur", () => {
  fullLock = false;
  if (activeKeys.size > 0) { activeKeys.clear(); syncPadHighlights(); sendManualState(true); }
});

loadOptions()
  .then(poll)
  .then(() => { if (state && state.mode === "live" && !state.mock) checkCar(); })
  .catch((e) => msg(e.message, true));
setStream();
startTelemetry();
setInterval(poll, 250);
