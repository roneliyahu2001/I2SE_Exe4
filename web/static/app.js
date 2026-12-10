// Ex4 Race Control — zero-build vanilla JS client
const $ = (id) => document.getElementById(id);
let state = null;
let view = "overlay";
let optionsLoaded = false;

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

function setStream() {
  $("stream").src = `/stream.mjpg?view=${view}&t=${Date.now()}`;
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
  optionsLoaded = true;
}

function render(st) {
  state = st;
  const t = st.telemetry;
  $("wheel").textContent = Number(t.wheel).toFixed(1);
  $("speed").textContent = Number(t.speed).toFixed(1);
  $("wheelDot").style.left = `${t.wheel}%`;
  $("wheelDir").textContent = t.wheel < 48 ? "LEFT" : t.wheel > 52 ? "RIGHT" : "STRAIGHT";
  $("speedBar").style.width = `${t.speed}%`;
  $("timer").textContent = `${Number(t.elapsed).toFixed(1)} s`;
  $("laps").textContent = t.laps;
  $("fps").textContent = Math.round(t.fps);
  const c = Math.round(t.confidence * 100);
  const conf = $("conf");
  conf.textContent = `${c}%`;
  conf.className = "v badge " + (c >= 55 ? "good" : c >= 25 ? "warn" : "bad");

  for (const b of document.querySelectorAll("#modeSeg button")) b.classList.toggle("active", b.dataset.mode === st.mode);
  for (const d of document.querySelectorAll(".mode-opts")) d.classList.toggle("show", d.dataset.for.split(" ").includes(st.mode));

  $("start").disabled = st.running || st.estop_latched;
  $("stop").disabled = !st.running;
  $("estopBanner").classList.toggle("hidden", !st.estop_latched);
  $("noframe").classList.toggle("hidden", t.frame > 0 || st.running);

  const conn = $("conn");
  conn.textContent = st.estop_latched ? "E-STOP" : st.running ? `RUNNING · ${st.mode.toUpperCase()}` : "IDLE";
  conn.className = "badge " + (st.estop_latched ? "bad" : st.running ? "good" : "");

  const hw = st.hardware;
  $("hwStatus").textContent = hw
    ? `${hw.mock ? "MOCK" : "CAR"} · pkts=${hw.packets_sent} · watchdog=${hw.watchdog_tripped ? "TRIPPED" : "ok"} · last=[${hw.last_packet_hex}]`
    : "Adapter idle";

  if (st.last_error) msg(st.last_error, true);
  else if (!st.running && st.last_summary) {
    const s = st.last_summary;
    msg(`Finished: ${s.frames} frames · ${s.processing_fps} FPS · valid ${s.valid_rate}% · laps ${s.laps} · violations ${s.violations}` +
        (s.recording ? ` · saved ${s.recording}` : ""));
  }
}

async function poll() {
  try { render(await api("/api/status")); }
  catch (e) { $("conn").textContent = "OFFLINE"; $("conn").className = "badge bad"; }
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
    msg(`Mode: ${mode}`);
    poll();
  } catch (e) { msg(e.message, true); }
}

// ---- wiring ----
$("estop").addEventListener("click", async () => {
  try { render(await api("/api/estop", "POST")); msg("E-STOP sent (10x stop burst)", true); }
  catch (e) { msg(e.message, true); }
});
$("clearEstop").addEventListener("click", async () => { render(await api("/api/estop/clear", "POST")); msg("E-STOP cleared"); });
$("start").addEventListener("click", async () => {
  try {
    if (state) await changeMode(state.mode);
    await api("/api/race/start", "POST", {
      duration: parseFloat($("duration").value) || 60,
      record: $("record").checked,
    });
    msg("Race started"); setStream(); poll();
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

$("cal_steering_trim").addEventListener("input", (e) => { $("trimOut").textContent = Number(e.target.value).toFixed(1); });
$("applyCal").addEventListener("click", async () => {
  try { await api("/api/calibration", "POST", calPayload()); msg("Calibration applied"); } catch (e) { msg(e.message, true); }
});
$("saveCal").addEventListener("click", async () => {
  try { await api("/api/calibration", "POST", calPayload()); const r = await api("/api/config/save", "POST"); msg(`Saved to ${r.path.split("/").slice(-2).join("/")}`); }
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

loadOptions().then(poll).catch((e) => msg(e.message, true));
setStream();
setInterval(poll, 250);
