/* Smart Traffic Command Center - Module 3 dashboard.
 * Polls GET /api/dashboard-state (and GET /api/logs on the Logs tab) every second.
 * JSON field names match central_hub/main.py and contracts/schemas.py exactly. */
(function () {
  "use strict";

  var POLL_MS = 1000;
  var LANES = ["N", "S", "E", "W"];
  var LANE_NAME = { N: "North", S: "South", E: "East", W: "West" };
  var C = { accent: "#2563EB", green: "#16A34A", amber: "#D97706", red: "#DC2626", text: "#0F172A", muted: "#64748B", border: "#E2E8F0" };
  var KOTHAMANGALAM = [10.0602, 76.6350];

  var state = { twinLive: null, data: null, online: false, failures: 0, view: "command", perfHistory: [], twin: { steps: 0, reward: 0, labels: [], pi: [], q: [] } };
  var charts = {};
  var map = null, marker = null;

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function num(v, d) { v = Number(v); return isFinite(v) ? v : (d || 0); }
  function fmtTime(iso) {
    if (!iso) return "--";
    var d = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + "Z");
    return isNaN(d) ? String(iso) : d.toLocaleTimeString();
  }
  function fmtDateTime(iso) {
    if (!iso) return "--";
    var d = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + "Z");
    return isNaN(d) ? String(iso) : d.toLocaleString();
  }

  /* ---------------------------------------------------------------- navigation */
  document.querySelectorAll(".nav-btn").forEach(function (btn) {
    btn.addEventListener("click", function () { showView(btn.dataset.view); });
  });
  function showView(name) {
    state.view = name;
    document.querySelectorAll(".nav-btn").forEach(function (b) { b.classList.toggle("active", b.dataset.view === name); });
    document.querySelectorAll(".view").forEach(function (v) { v.classList.toggle("active", v.id === "view-" + name); });
    if (name === "command" && map) setTimeout(function () { map.invalidateSize(); }, 50);
    if (name === "logs") pollLogs();
    if (name === "cctv" && state.data) renderCctv(state.data);
    Object.keys(charts).forEach(function (k) { charts[k].resize(); });
  }

  /* ---------------------------------------------------------------- schematic */
  var SVGNS = "http://www.w3.org/2000/svg";
  function s(tag, attrs, parent) {
    var e = document.createElementNS(SVGNS, tag);
    Object.keys(attrs || {}).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(e);
    return e;
  }
  var sch = { lanes: {} };

  function buildSchematic() {
    var svg = $("schematic");
    // viewBox is 600x616: the extra 16px keeps the South lane subtitle (y=608) from clipping
    s("rect", { x: 0, y: 0, width: 600, height: 616, fill: "#F1F5F9" }, svg);
    s("rect", { x: 220, y: 0, width: 160, height: 616, fill: "#CBD5E1" }, svg);
    s("rect", { x: 0, y: 220, width: 600, height: 160, fill: "#CBD5E1" }, svg);
    s("line", { x1: 300, y1: 0, x2: 300, y2: 220, stroke: "#fff", "stroke-width": 2, "stroke-dasharray": "10 8" }, svg);
    s("line", { x1: 300, y1: 380, x2: 300, y2: 616, stroke: "#fff", "stroke-width": 2, "stroke-dasharray": "10 8" }, svg);
    s("line", { x1: 0, y1: 300, x2: 220, y2: 300, stroke: "#fff", "stroke-width": 2, "stroke-dasharray": "10 8" }, svg);
    s("line", { x1: 380, y1: 300, x2: 600, y2: 300, stroke: "#fff", "stroke-width": 2, "stroke-dasharray": "10 8" }, svg);
    s("rect", { x: 220, y: 220, width: 160, height: 160, fill: "#B6C2D2" }, svg);

    // geometry per approach: head position, queue bar origin + direction, label position
    var geo = {
      N: { hx: 392, hy: 150, bar: { x: 255, y: 215, w: 22, h: -190, vertical: true }, lx: 300, ly: 20 },
      S: { hx: 190, hy: 440, bar: { x: 323, y: 385, w: 22, h: 190, vertical: true }, lx: 300, ly: 590 },
      E: { hx: 440, hy: 392, bar: { x: 385, y: 255, w: 190, h: 22, vertical: false, dir: 1 }, lx: 592, ly: 250, anchor: "end" },
      W: { hx: 150, hy: 190, bar: { x: 215, y: 323, w: -190, h: 22, vertical: false, dir: -1 }, lx: 8, ly: 250, anchor: "start" }
    };
    LANES.forEach(function (ln) {
      var g = geo[ln], o = { geo: g };
      // queue track + fill
      var b = g.bar;
      var tx = Math.min(b.x, b.x + (b.vertical ? 0 : b.w)), ty = Math.min(b.y, b.y + (b.vertical ? b.h : 0));
      s("rect", { x: tx, y: ty, width: Math.abs(b.w), height: Math.abs(b.h), rx: 4, fill: "#E2E8F0" }, svg);
      o.fill = s("rect", { x: tx, y: ty, width: 0, height: 0, rx: 4, fill: C.accent, opacity: 0.85 }, svg);
      // signal head
      var grp = s("g", { transform: "translate(" + g.hx + "," + g.hy + ")" }, svg);
      s("rect", { x: -13, y: -36, width: 26, height: 72, rx: 6, fill: "#fff", stroke: "#94A3B8" }, grp);
      o.red = s("circle", { cx: 0, cy: -22, r: 8, class: "sig-red" }, grp);
      o.yel = s("circle", { cx: 0, cy: 0, r: 8, class: "sig-yel" }, grp);
      o.grn = s("circle", { cx: 0, cy: 22, r: 8, class: "sig-grn" }, grp);
      // label + counts
      o.title = s("text", { x: g.lx, y: g.ly, "text-anchor": g.anchor || "middle", "font-size": 15, "font-weight": 700, fill: C.text }, svg);
      o.title.textContent = LANE_NAME[ln];
      o.info = s("text", { x: g.lx, y: g.ly + 18, "text-anchor": g.anchor || "middle", "font-size": 12, fill: C.muted }, svg);
      // incident marker
      var inc = s("g", { transform: "translate(" + (ln === "N" ? 300 : ln === "S" ? 300 : ln === "E" ? 450 : 150) + "," + (ln === "N" ? 120 : ln === "S" ? 480 : 300) + ")", visibility: "hidden" }, svg);
      o.incBg = s("rect", { x: -44, y: -14, width: 88, height: 28, rx: 14, fill: C.red, class: "flash" }, inc);
      o.incTx = s("text", { x: 0, y: 5, "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: "#fff" }, inc);
      o.inc = inc;
      sch.lanes[ln] = o;
    });
    sch.center = s("text", { x: 300, y: 305, "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: C.text }, svg);
  }

  function lightFor(phase, lane) {
    if (phase === "ALL_RED" || !phase) return "R";
    var idx = phase.indexOf("_");
    var name = phase.slice(0, idx), kind = phase.slice(idx + 1);
    if (name.charAt(0) !== lane) return "R";
    return kind === "GREEN" ? "G" : kind === "YELLOW" ? "Y" : "R";
  }

  function renderSchematic(d) {
    LANES.forEach(function (ln) {
      var o = sch.lanes[ln], m = (d.lanes || {})[ln] || {}, light = lightFor(d.phase, ln);
      o.red.classList.toggle("on", light === "R");
      o.yel.classList.toggle("on", light === "Y");
      o.grn.classList.toggle("on", light === "G");
      o.info.textContent = num(m.count) + " veh · " + num(m.queue_m).toFixed(1) + " m · " + (num(m.density) * 100).toFixed(0) + "%";
      var frac = Math.max(0, Math.min(1, num(m.queue_m) / 100));
      var b = o.geo.bar;
      if (b.vertical) {
        var len = Math.abs(b.h) * frac;
        o.fill.setAttribute("width", Math.abs(b.w));
        o.fill.setAttribute("height", len);
        o.fill.setAttribute("y", b.h < 0 ? b.y - len : b.y);
      } else {
        var wl = Math.abs(b.w) * frac;
        o.fill.setAttribute("height", Math.abs(b.h));
        o.fill.setAttribute("width", wl);
        o.fill.setAttribute("x", b.w < 0 ? b.x - wl : b.x);
      }
      o.fill.setAttribute("fill", frac > 0.75 ? C.red : frac > 0.45 ? C.amber : C.accent);
      var emg = d.emergency && d.emergency.detected && d.emergency.lane === ln;
      var acc = d.accident && d.accident.detected && d.accident.lane === ln;
      o.inc.setAttribute("visibility", emg || acc ? "visible" : "hidden");
      if (emg || acc) {
        o.incBg.setAttribute("fill", emg ? C.red : C.amber);
        o.incTx.textContent = emg ? "AMBULANCE" : "ACCIDENT";
      }
    });
    sch.center.textContent = d.phase ? d.phase.replace("_", " ") + " " + num(d.remaining_s) + "s" : "";
  }

  /* ---------------------------------------------------------------- leaflet */
  function initMap() {
    if (typeof L === "undefined") { $("leafletMap").textContent = "Leaflet failed to load (offline?)."; return; }
    map = L.map("leafletMap").setView(KOTHAMANGALAM, 16);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" }).addTo(map);
    marker = L.circleMarker(KOTHAMANGALAM, { radius: 14, color: "#fff", weight: 3, fillColor: C.accent, fillOpacity: 1 }).addTo(map);
    marker.bindPopup("Intersection: waiting for data");
  }
  function renderMap(d) {
    if (!marker) return;
    var emg = d.emergency && d.emergency.detected, acc = d.accident && d.accident.detected;
    marker.setStyle({ fillColor: emg ? C.red : acc ? C.amber : C.green });
    var html = "<b>Kothamangalam junction</b><br>Mode: " + d.mode + "<br>Phase: " + d.phase + " (" + num(d.remaining_s) + "s)";
    marker.setPopupContent(html);
  }
  $("tglSchematic").addEventListener("click", function () { setMapMode(false); });
  $("tglMap").addEventListener("click", function () { setMapMode(true); });
  function setMapMode(showMap) {
    $("schematicWrap").classList.toggle("hidden", showMap);
    $("leafletMap").classList.toggle("hidden", !showMap);
    $("tglMap").classList.toggle("active", showMap);
    $("tglSchematic").classList.toggle("active", !showMap);
    if (showMap && map) setTimeout(function () { map.invalidateSize(); }, 50);
  }

  /* ---------------------------------------------------------------- charts */
  function initCharts() {
    if (typeof Chart === "undefined") return;
    Chart.defaults.font.family = "system-ui, sans-serif";
    Chart.defaults.color = C.muted;
    var opts = { responsive: true, maintainAspectRatio: false, animation: { duration: 250 }, plugins: { legend: { position: "bottom", labels: { boxWidth: 10 } } } };
    charts.lanes = new Chart($("chartLanes"), {
      type: "bar",
      data: { labels: LANES, datasets: [
        { label: "Vehicles", data: [0, 0, 0, 0], backgroundColor: C.accent, yAxisID: "y" },
        { label: "Queue (m)", data: [0, 0, 0, 0], backgroundColor: C.amber, yAxisID: "y1" }] },
      options: Object.assign({}, opts, { scales: { y: { beginAtZero: true, title: { display: true, text: "vehicles" } }, y1: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "metres" } } } })
    });
    charts.forecast = new Chart($("chartForecast"), {
      type: "bar",
      data: { labels: LANES, datasets: [
        { label: "Current", data: [0, 0, 0, 0], backgroundColor: C.accent },
        { label: "Forecast +5 min", data: [0, 0, 0, 0], backgroundColor: "#93C5FD" }] },
      options: Object.assign({}, opts, { scales: { y: { beginAtZero: true } } })
    });
    charts.perf = new Chart($("chartPerf"), {
      type: "line",
      data: { labels: [], datasets: [{ data: [], borderColor: C.green, backgroundColor: "rgba(22,163,74,.12)", fill: true, pointRadius: 0, tension: 0.3, borderWidth: 2 }] },
      options: { responsive: true, maintainAspectRatio: false, animation: false, plugins: { legend: { display: false }, tooltip: { enabled: false } }, scales: { x: { display: false }, y: { display: false, min: 0, max: 100 } } }
    });
    charts.twin = new Chart($("chartTwin"), {
      type: "line",
      data: { labels: [], datasets: [
        { label: "Policy confidence (%) / performance index", data: [], borderColor: C.green, yAxisID: "y", pointRadius: 0, tension: 0.3 },
        { label: "Episode reward (live RL) / total queue (m)", data: [], borderColor: C.amber, yAxisID: "y1", pointRadius: 0, tension: 0.3 }] },
      options: Object.assign({}, opts, { animation: false, scales: { y: { min: 0, max: 100 }, y1: { position: "right", grid: { drawOnChartArea: false } } } })
    });
  }

  function renderCharts(d) {
    var cur = LANES.map(function (l) { return num(((d.lanes || {})[l] || {}).count); });
    var que = LANES.map(function (l) { return num(((d.lanes || {})[l] || {}).queue_m); });
    var fc = LANES.map(function (l) { return num((d.forecast_5min || {})[l]); });
    if (charts.lanes) { charts.lanes.data.datasets[0].data = cur; charts.lanes.data.datasets[1].data = que; charts.lanes.update(); }
    if (charts.forecast) { charts.forecast.data.datasets[0].data = cur; charts.forecast.data.datasets[1].data = fc; charts.forecast.update(); }

    var pi = num(d.performance_index);
    $("perfValue").textContent = pi.toFixed(0);
    var arc = $("gaugeArc");
    arc.setAttribute("stroke-dasharray", pi + " 100");
    arc.style.stroke = pi >= 66 ? C.green : pi >= 40 ? C.amber : C.red;
    var avgQ = que.reduce(function (a, b) { return a + b; }, 0) / 4;
    // estimate: ~7.5 m per queued vehicle discharging at ~2 s headway
    $("avgWait").textContent = (avgQ / 7.5 * 2.0).toFixed(1) + " s";
    state.perfHistory.push(pi);
    if (state.perfHistory.length > 60) state.perfHistory.shift();
    if (charts.perf) {
      charts.perf.data.labels = state.perfHistory.map(function (_, i) { return i; });
      charts.perf.data.datasets[0].data = state.perfHistory.slice();
      charts.perf.update();
    }
  }

  /* ---------------------------------------------------------------- header + alerts */
  function renderHeader(d) {
    var badge = $("modeBadge");
    var mode = d.mode || "ADAPTIVE";
    badge.className = "badge " + (mode === "EMERGENCY_PREEMPT" ? "badge-emergency" : mode === "ACCIDENT_ALERT" ? "badge-accident" : "badge-adaptive");
    badge.textContent = mode === "EMERGENCY_PREEMPT" ? "EMERGENCY PREEMPT" : mode === "ACCIDENT_ALERT" ? "ACCIDENT ALERT" : "ADAPTIVE";
    $("phaseName").textContent = (d.phase || "--").replace("_", " ");
    $("phaseCountdown").textContent = num(d.remaining_s) + "s";
    var ser = d.serial || {};
    $("serialDot").className = "dot " + (ser.connected ? "dot-on" : "dot-bad");
    $("serialText").textContent = ser.connected ? "connected (" + ser.target + ")" : "disconnected (" + (ser.target || "no target") + ")";

    var emg = d.emergency && d.emergency.detected, acc = d.accident && d.accident.detected;
    var banner = $("alertBanner");
    if (emg || acc) {
      var parts = [];
      if (emg) parts.push("EMG: emergency vehicle on " + LANE_NAME[d.emergency.lane] + " approach, signal preempted");
      if (acc) parts.push("ACC: accident on " + LANE_NAME[d.accident.lane] + " approach, reroute advised");
      banner.textContent = parts.join("   |   ");
      banner.className = "banner" + (emg ? "" : " amber");
    } else {
      banner.className = "banner hidden";
    }
  }

  function renderAlerts(d) {
    var ul = $("alertFeed");
    ul.textContent = "";
    var rows = (d.alerts || []).slice(0, 10);
    if (!rows.length) { ul.appendChild(el("li", "empty", "No alerts yet")); return; }
    rows.forEach(function (a) {
      var li = el("li");
      li.appendChild(el("time", null, fmtTime(a.logged_at)));
      var t = String(a.event_type || "");
      li.appendChild(el("span", "tag " + (/EMERGENCY_PREEMPT/.test(t) ? "red" : /ACCIDENT_REROUTE/.test(t) ? "amber" : "green"), t.replace(/_/g, " ")));
      if (a.lane) li.appendChild(el("span", "lane-badge", a.lane));
      li.appendChild(el("span", null, a.detail || ""));
      ul.appendChild(li);
    });
  }

  function renderHub(online, d) {
    $("hubDot").className = "dot " + (online ? "dot-on" : state.failures > 0 ? "dot-warn" : "dot-off");
    $("hubText").textContent = online ? "online · " + ((d && d.storage_backend) || "?") : "offline, reconnecting (" + state.failures + ")";
    document.querySelector(".main").style.opacity = online || !state.data ? "1" : "0.85";
  }

  /* ---------------------------------------------------------------- CCTV grid */
  function buildCctv() {
    var grid = $("cctvGrid");
    LANES.forEach(function (ln) {
      var cam = el("div", "cam"); cam.id = "cam-" + ln;
      var cv = el("canvas"); cv.width = 640; cv.height = 360;
      var cap = el("div", "cap");
      cap.appendChild(el("span", null, "CAM " + ln + " · " + LANE_NAME[ln]));
      var tag = el("span", null, "--"); tag.id = "camTag-" + ln; cap.appendChild(tag);
      var st = el("div", "stat", "--"); st.id = "camStat-" + ln;
      cam.appendChild(cv); cam.appendChild(cap); cam.appendChild(st);
      grid.appendChild(cam);
    });
  }
  /* live annotated frame from the vision module (shown only while fresh) */
  function pollVisionFeed() {
    var box = $("visionLive"), img = $("visionFeed");
    if (!box || !img || state.view !== "cctv") return;
    var probe = new Image();
    probe.onload = function () { img.src = probe.src; box.hidden = false; };
    probe.onerror = function () { box.hidden = true; };
    probe.src = "/api/vision/frame?t=" + Date.now();
  }
  setInterval(pollVisionFeed, 1000);

  function renderCctv(d) {
    LANES.forEach(function (ln) {
      var m = (d.lanes || {})[ln] || {};
      var cv = $("cam-" + ln).querySelector("canvas"), g = cv.getContext("2d"), W = cv.width, H = cv.height;
      var emg = d.emergency && d.emergency.detected && d.emergency.lane === ln;
      var acc = d.accident && d.accident.detected && d.accident.lane === ln;
      var light = lightFor(d.phase, ln);
      g.fillStyle = "#94A3B8"; g.fillRect(0, 0, W, H);
      g.fillStyle = "#64748B"; g.fillRect(0, H * 0.35, W, H * 0.65);
      g.strokeStyle = "#fff"; g.setLineDash([24, 18]); g.lineWidth = 3;
      g.beginPath(); g.moveTo(0, H * 0.67); g.lineTo(W, H * 0.67); g.stroke(); g.setLineDash([]);
      g.fillStyle = "#fff"; g.fillRect(W - 90, H * 0.35, 8, H * 0.65); // stop line
      var n = Math.min(num(m.count), 24);
      for (var i = 0; i < n; i++) {
        var row = i % 2, col = Math.floor(i / 2);
        var x = W - 130 - col * 46, y = H * (row ? 0.74 : 0.45), w = 38, h = 24;
        if (x < 10) break;
        var special = (emg || acc) && i === 0;
        var col2 = special ? (emg ? C.red : C.amber) : C.accent;
        g.fillStyle = "#E2E8F0"; g.fillRect(x, y, w, h);
        g.strokeStyle = col2; g.lineWidth = 2; g.strokeRect(x - 2, y - 2, w + 4, h + 4);
        g.fillStyle = col2; g.font = "10px sans-serif";
        g.fillText(special ? (emg ? "AMBULANCE" : "ACCIDENT") : "veh " + (i + 1), x - 2, y - 5);
      }
      g.fillStyle = light === "G" ? C.green : light === "Y" ? C.amber : C.red;
      g.beginPath(); g.arc(W - 30, 30, 12, 0, 6.283); g.fill();
      $("camTag-" + ln).textContent = light === "G" ? "GREEN" : light === "Y" ? "YELLOW" : "RED";
      $("camStat-" + ln).textContent = num(m.count) + " vehicles · queue " + num(m.queue_m).toFixed(1) + " m · density " + (num(m.density) * 100).toFixed(0) + "%";
      $("cam-" + ln).classList.toggle("alert", !!(emg || acc));
    });
  }

  /* ---------------------------------------------------------------- digital twin */
  function renderTwin(d) {
    $("twDecision").textContent = d.decision_source || "--";
    $("twLane").textContent = d.active_lane ? LANE_NAME[d.active_lane] || d.active_lane : "--";
    $("twPhase").textContent = d.phase || "--";
    $("twMode").textContent = d.mode || "--";
    $("twPayload").textContent = d.last_payload_timestamp ? fmtTime(d.last_payload_timestamp) : "no vision data yet";
    var totalQ = LANES.reduce(function (a, l) { return a + num(((d.lanes || {})[l] || {}).queue_m); }, 0);
    var t = state.twin;
    t.steps++; t.reward += -totalQ / 100;
    t.labels.push(t.steps); t.pi.push(num(d.performance_index)); t.q.push(totalQ);
    if (t.labels.length > 120) { t.labels.shift(); t.pi.shift(); t.q.shift(); }
    var live = state.twinLive && state.twinLive.available ? state.twinLive : null;
    var labels = t.labels, series0 = t.pi, series1 = t.q;
    $("twRewardLabel").textContent = live ? "Episode reward (live RL)" : "Episode reward (proxy)";
    if (live) {
      var h = live.history || [];
      labels = h.map(function (p) { return p.step; });
      series0 = h.map(function (p) { return Math.round(num(p.confidence) * 100); });
      series1 = h.map(function (p) { return num(p.reward); });
      $("twSteps").textContent = live.episode_steps;
      $("twReward").textContent = num(live.episode_reward).toFixed(2);
      $("twPolicy").textContent = live.policy_source === "trained-checkpoint" ? "trained MADDPG checkpoint" : "deterministic prior (untrained)";
      $("twConf").textContent = (num(live.policy_confidence) * 100).toFixed(0) + "%";
      var ag = live.agents || {};
      $("twJ1").textContent = ag.J1 ? ag.J1.action + " (" + (num(ag.J1.confidence) * 100).toFixed(0) + "%)" : "--";
      $("twJ2").textContent = ag.J2 ? ag.J2.action + " (" + (num(ag.J2.confidence) * 100).toFixed(0) + "%, projected)" : "--";
      var tr = live.training;
      $("twTrain").textContent = tr ? num(tr.eval_reward_greedy_policy).toFixed(1) + " vs " + num(tr.eval_reward_fixed_time).toFixed(1) + " (" + tr.episodes + " ep, " + tr.backend + ")" : "no training run yet";
    } else {
      $("twSteps").textContent = t.steps;
      $("twReward").textContent = t.reward.toFixed(1);
      $("twPolicy").textContent = "digital twin offline"; $("twConf").textContent = "--";
      $("twJ1").textContent = "--"; $("twJ2").textContent = "--"; $("twTrain").textContent = "--";
    }
    if (charts.twin) {
      charts.twin.data.labels = labels.slice();
      charts.twin.data.datasets[0].data = series0.slice();
      charts.twin.data.datasets[1].data = series1.slice();
      if (state.view === "twin") charts.twin.update();
    }
    var tb = $("twTable"); tb.textContent = "";
    LANES.forEach(function (l) {
      var m = (d.lanes || {})[l] || {}, tr = el("tr");
      [l, num(m.count), num(m.queue_m).toFixed(1), num(m.density).toFixed(2), num((d.forecast_5min || {})[l])].forEach(function (v) { tr.appendChild(el("td", null, v)); });
      tb.appendChild(tr);
    });
  }
  $("twReset").addEventListener("click", function () {
    state.twin = { steps: 0, reward: 0, labels: [], pi: [], q: [] };
    fetch("/api/digital-twin/reset", { method: "POST" }).catch(function () {});
  });
  function pollTwin() {
    fetch("/api/digital-twin/status", { cache: "no-store" }).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (j) { state.twinLive = j; }).catch(function () { state.twinLive = null; });
  }

  /* ---------------------------------------------------------------- logs */
  var logData = { events: [], traffic: [], backend: "" };
  var EVENT_COLS = [["logged_at", "Time"], ["event_type", "Event"], ["lane", "Lane"], ["detail", "Detail"]];
  var TRAFFIC_COLS = [["logged_at", "Time"], ["phase", "Phase"], ["mode", "Mode"], ["remaining_s", "Rem (s)"],
    ["n_count", "N"], ["s_count", "S"], ["e_count", "E"], ["w_count", "W"],
    ["n_queue_m", "N q(m)"], ["s_queue_m", "S q(m)"], ["e_queue_m", "E q(m)"], ["w_queue_m", "W q(m)"],
    ["emergency_lane", "EMG"], ["accident_lane", "ACC"]];

  function renderLogs() {
    var which = $("logTable").value, cols = which === "events" ? EVENT_COLS : TRAFFIC_COLS;
    var lane = $("logLane").value, q = $("logSearch").value.trim().toLowerCase();
    var rows = (which === "events" ? logData.events : logData.traffic).filter(function (r) {
      if (lane) {
        var inLane = which === "events" ? r.lane === lane : (r.emergency_lane === lane || r.accident_lane === lane);
        if (!inLane) return false;
      }
      if (q) return cols.some(function (c) { return String(r[c[0]] == null ? "" : r[c[0]]).toLowerCase().indexOf(q) !== -1; });
      return true;
    });
    var thead = document.querySelector("#logTableEl thead"), tbody = document.querySelector("#logTableEl tbody");
    thead.textContent = ""; tbody.textContent = "";
    var hr = el("tr"); cols.forEach(function (c) { hr.appendChild(el("th", null, c[1])); }); thead.appendChild(hr);
    rows.forEach(function (r) {
      var tr = el("tr");
      cols.forEach(function (c) {
        var v = r[c[0]];
        if (c[0] === "logged_at") v = fmtDateTime(v);
        else if (typeof v === "number" && !Number.isInteger(v)) v = v.toFixed(2);
        tr.appendChild(el("td", null, v == null ? "-" : v));
      });
      tbody.appendChild(tr);
    });
    $("logCount").textContent = rows.length + " rows";
    $("logBackend").textContent = logData.backend ? "storage: " + logData.backend : "";
  }
  ["logTable", "logLane"].forEach(function (id) { $(id).addEventListener("change", renderLogs); });
  $("logSearch").addEventListener("input", renderLogs);

  function pollLogs() {
    return fetch("/api/logs", { cache: "no-store" }).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (j) {
      logData.events = j.emergency_events || [];
      logData.traffic = j.traffic_logs || [];
      logData.backend = j.storage_backend || "";
      renderLogs();
    }).catch(function () { $("logBackend").textContent = "logs unavailable (hub offline)"; });
  }

  /* ---------------------------------------------------------------- main poll */
  function render(d) {
    renderHeader(d); renderSchematic(d); renderMap(d); renderCharts(d); renderAlerts(d); renderTwin(d);
    if (state.view === "cctv") renderCctv(d);
  }

  var inFlight = false;
  function poll() {
    if (!inFlight) {
      inFlight = true;
      var ctl = typeof AbortController !== "undefined" ? new AbortController() : null;
      var timer = setTimeout(function () { if (ctl) ctl.abort(); }, 4000);
      fetch("/api/dashboard-state", { cache: "no-store", signal: ctl ? ctl.signal : undefined }).then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      }).then(function (d) {
        state.data = d; state.online = true; state.failures = 0;
        renderHub(true, d); render(d);
      }).catch(function () {
        state.online = false; state.failures++;
        renderHub(false, null);
        $("serialDot").className = "dot dot-off"; $("serialText").textContent = "unknown (hub offline)";
      }).then(function () { clearTimeout(timer); inFlight = false; });
      pollTwin();
    }
    if (state.view === "logs") pollLogs();
  }

  function tickClock() { $("clock").textContent = new Date().toLocaleTimeString(); }

  buildSchematic(); buildCctv(); initCharts(); initMap();
  tickClock(); setInterval(tickClock, 1000);
  poll(); setInterval(poll, POLL_MS);
})();
