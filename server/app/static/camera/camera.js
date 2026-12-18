// Camera node: streams the phone's live camera, or a video from the phone, as JPEG frames over
// WebSocket (protocol v1), one frame at a time. The server checks the newest frame of each camera.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
  const playBtn = $("play"), conn = $("conn"), msg = $("msg");

  const state = {
    position: null, file: null, source: null, stream: null, streaming: false, ws: null, replaced: false,
    seq: 0, sent: 0, dropped: 0, lastSent: 0, encoding: false, backoff: 1000,
    fps: 30, quality: 0.7, rtt: null,
    // adaptive sending: the target from the server (or the phone's own settings) times a level 0.4..1
    target: { fps: 30, quality: 0.7 }, level: 1, goodTicks: 0, adaptive: { on: true, rtt_ms: 400 }, wakeLock: null, timers: [], retryTimer: null,
  };
  const MAX_BUFFERED = 512 * 1024; // skip frames if the network falls behind

  $("server").value = localStorage.getItem("da.server") || location.host;
  $("quality").value = localStorage.getItem("da.quality") || 0.7;
  $("fps").value = localStorage.getItem("da.fps") || 30;
  for (const id of ["server", "quality", "fps"]) {
    $(id).addEventListener("change", () => { try { localStorage.setItem("da." + id, $(id).value); } catch {} });
  }

  function setConn(text, cls) { conn.textContent = text; conn.className = "pill " + cls; }
  function apiBase() { return location.protocol + "//" + $("server").value.trim(); }
  function wsBase() { return (location.protocol === "https:" ? "wss://" : "ws://") + $("server").value.trim(); }
  function updatePlay() {
    playBtn.disabled = !(state.position && state.source) && !state.streaming;
    playBtn.textContent = state.streaming ? "Stop" : "Play";
    playBtn.classList.toggle("stop", state.streaming);
  }

  // ---- position buttons + taken positions ----
  document.querySelectorAll(".pos").forEach((b) => b.addEventListener("click", () => {
    if (state.streaming) return;
    state.position = b.dataset.pos;
    document.querySelectorAll(".pos").forEach((x) => x.classList.toggle("selected", x === b));
    $("sPos").textContent = state.position;
    updatePlay();
  }));
  async function refreshTaken() {
    if (state.streaming) return;
    try {
      const r = await fetch(apiBase() + "/api/status");
      const s = await r.json();
      document.querySelectorAll(".pos").forEach((b) => {
        const cam = s.cameras[b.dataset.pos];
        const taken = cam && cam.status === "online";
        b.classList.toggle("taken", taken);
        b.querySelector("small").textContent = taken ? "in use (will replace)" : "free";
      });
      if (conn.textContent === "server?") setConn("idle", "off");
    } catch { setConn("server?", "bad"); }
  }
  refreshTaken();
  setInterval(refreshTaken, 3000);

  // ---- video file ----
  $("file").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (!f) return;
    state.file = f;
    state.source = "file";
    $("fileName").textContent = f.name;
    markSource();
    video.srcObject = null;
    if (video.src) URL.revokeObjectURL(video.src);
    video.src = URL.createObjectURL(f);
    video.load();
    updatePlay();
  });

  // ---- or the phone's own camera (live). Browsers allow it only on HTTPS pages (run_server.bat https). ----
  function markSource() {
    $("useCamera").classList.toggle("selected", state.source === "camera");
    $("useFile").classList.toggle("selected", state.source === "file");
  }
  $("useCamera").addEventListener("click", () => {
    if (state.streaming) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      $("fileName").textContent = "The camera needs the HTTPS address: start the server with run_server.bat https and open https://<laptop>:8443/camera/live.html";
      return;
    }
    state.source = "camera";
    $("fileName").textContent = "Phone camera (live)";
    markSource();
    updatePlay();
  });
  async function openCamera() {
    const s = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    state.stream = s;
    if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute("src"); }
    video.srcObject = s;
  }
  function closeCamera() {
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
    if (state.source === "camera") video.srcObject = null;
  }

  // ---- WebSocket ----
  function connect() {
    if (!state.streaming || document.hidden) return; // hidden: we reconnect when the page is visible again
    if (state.ws && state.ws.readyState <= 1) return; // already connecting or open
    clearTimeout(state.retryTimer);
    setConn(state.ws ? "reconnecting" : "connecting", "wait");
    const ws = new WebSocket(wsBase() + "/ws/camera/" + state.position);
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "hello", position: state.position, client: "camera-web/1.0",
        width: canvas.width, height: canvas.height, fps: state.fps,
        video_name: state.source === "camera" ? "phone camera" : state.file ? state.file.name : "" }));
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      const m = JSON.parse(ev.data);
      if (m.type === "ack") { setConn("live", "live"); state.backoff = 1000; msg.textContent = "Server accepted " + m.position + " (session " + m.session_id + ")"; }
      else if (m.type === "config") {
        // This camera's frame rate and picture size (front sends more than the sides). The phone's
        // own settings win if the user changed them. Sent again when the settings change.
        if (!localStorage.getItem("da.fps")) state.target.fps = m.fps;
        if (!localStorage.getItem("da.quality")) state.target.quality = m.jpeg_quality;
        if (m.width && m.height) { canvas.width = m.width; canvas.height = m.height; }
        if (m.adaptive) state.adaptive = m.adaptive;
        applyLevel();
        $("sRes").textContent = canvas.width + "x" + canvas.height;
      }
      else if (m.type === "pong") { state.rtt = performance.now() - m.t; $("sRtt").textContent = Math.round(state.rtt) + " ms"; }
      else if (m.type === "replaced") { state.replaced = true; msg.textContent = "Another phone took this position."; stop(); setConn("replaced", "bad"); }
      else if (m.type === "error") { msg.textContent = "Server error: " + m.message; }
    };
    ws.onclose = () => {
      if (state.ws !== ws) return; // an old socket
      if (!state.streaming || state.replaced) return;
      if (document.hidden) {
        setConn("paused", "wait");
        return;
      }
      setConn("reconnecting", "wait");
      const wait = state.backoff;
      state.backoff = Math.min(state.backoff * 2, 5000);
      state.retryTimer = setTimeout(connect, wait);
    };
  }

  // ---- adaptive sending: slow Wi-Fi -> fewer frames and lower quality, then back up ----
  function applyLevel() {
    state.fps = Math.max(5, Math.round(state.target.fps * state.level));
    state.quality = Math.max(0.4, Number((state.target.quality - (1 - state.level) * 0.5).toFixed(2)));
  }
  /** Called every 2 s with the frames sent and skipped since the last call. */
  function adapt(sent, dropped) {
    if (!state.adaptive.on) { state.level = 1; applyLevel(); return; }
    const ws = state.ws;
    const slow = (state.rtt != null && state.rtt > state.adaptive.rtt_ms)
      || dropped > Math.max(2, sent * 0.15)
      || (ws && ws.bufferedAmount > MAX_BUFFERED / 2);
    if (slow) { state.level = Math.max(0.4, state.level - 0.2); state.goodTicks = 0; }
    else if (state.level < 1 && ++state.goodTicks >= 3) { state.level = Math.min(1, state.level + 0.1); state.goodTicks = 0; }
    applyLevel();
    $("sAdapt").textContent = state.level < 1 ? `slowed to ${state.fps} fps (weak Wi-Fi)` : "";
  }

  // ---- frames ----
  function drawContain() {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return false;
    const cw = canvas.width, ch = canvas.height;
    const s = Math.min(cw / vw, ch / vh);
    const w = vw * s, h = vh * s;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, cw, ch);
    ctx.drawImage(video, (cw - w) / 2, (ch - h) / 2, w, h);
    return true;
  }

  function sendFrame() {
    const ws = state.ws;
    if (!state.streaming || document.hidden || !ws || ws.readyState !== 1) return;
    const now = performance.now();
    if (now - state.lastSent < 1000 / state.fps - 3) return;
    if (state.encoding || ws.bufferedAmount > MAX_BUFFERED) { state.dropped++; return; }
    if (!drawContain()) return;
    state.lastSent = now;
    state.encoding = true;
    const captureTs = performance.timeOrigin + performance.now();
    canvas.toBlob(async (blob) => {
      state.encoding = false;
      if (!blob || ws.readyState !== 1) return;
      const jpeg = new Uint8Array(await blob.arrayBuffer());
      const buf = new ArrayBuffer(16 + jpeg.length);
      const dv = new DataView(buf);
      dv.setUint8(0, 1); dv.setUint8(1, 1);
      dv.setUint32(2, state.seq >>> 0, true);
      dv.setFloat64(6, captureTs, true);
      dv.setUint16(14, 0, true);
      new Uint8Array(buf, 16).set(jpeg);
      ws.send(buf);
      state.seq = (state.seq + 1) >>> 0;
      state.sent++;
    }, "image/jpeg", state.quality);
  }

  function frameLoop() {
    if (!state.streaming) return;
    sendFrame();
    if ("requestVideoFrameCallback" in video) video.requestVideoFrameCallback(frameLoop);
  }

  // ---- phase B: the phone's motion sensors and GPS speed (optional, front camera only) ----
  // Browsers give devicemotion and geolocation only on HTTPS pages (isSecureContext). Without
  // them nothing is sent and the server keeps using the video alone. Samples use the same clock
  // as the frames (performance.timeOrigin + ms). Sent every 0.5 s as one small `motion` message.
  const sensors = { samples: [], speed: null, speedT: null, watch: null, on: false };
  function onMotion(e) {
    const a = e.acceleration, g = e.accelerationIncludingGravity;
    if (!a || a.x == null) return;
    const row = [performance.timeOrigin + e.timeStamp, a.x, a.y, a.z];
    if (g && g.x != null) row.push(g.x, g.y, g.z);
    if (sensors.samples.length < 200) sensors.samples.push(row);
  }
  async function startSensors() {
    if (state.position !== "front" || !window.isSecureContext) return;
    try {
      if (typeof DeviceMotionEvent !== "undefined" && DeviceMotionEvent.requestPermission) {
        if ((await DeviceMotionEvent.requestPermission()) !== "granted") return; // iPhone asks once
      }
    } catch { return; }
    if (!state.streaming) return; // stopped while the phone was asking
    window.addEventListener("devicemotion", onMotion);
    if (navigator.geolocation) {
      sensors.watch = navigator.geolocation.watchPosition((p) => {
        if (p.coords.speed != null) { sensors.speed = p.coords.speed; sensors.speedT = p.timestamp; }
      }, () => {}, { enableHighAccuracy: true, maximumAge: 0 });
    }
    sensors.on = true;
    state.timers.push(setInterval(() => {
      const ws = state.ws;
      if (!ws || ws.readyState !== 1 || (!sensors.samples.length && sensors.speed == null)) return;
      const m = { type: "motion", samples: sensors.samples };
      if (sensors.speed != null) { m.speed_mps = sensors.speed; m.speed_t = sensors.speedT; }
      ws.send(JSON.stringify(m));
      sensors.samples = []; sensors.speed = null;
    }, 500));
  }
  function stopSensors() {
    window.removeEventListener("devicemotion", onMotion);
    if (sensors.watch != null) navigator.geolocation.clearWatch(sensors.watch);
    sensors.watch = null; sensors.on = false; sensors.samples = []; sensors.speed = null;
  }

  // ---- start / stop ----
  async function start() {
    state.target = { fps: Number($("fps").value) || 30, quality: Number($("quality").value) || 0.7 };
    state.level = 1; state.goodTicks = 0;
    applyLevel();
    state.streaming = true; state.replaced = false; state.ws = null;
    state.seq = 0; state.sent = 0; state.dropped = 0; state.backoff = 1000;
    document.querySelectorAll(".pos").forEach((b) => (b.disabled = true));
    $("file").disabled = true; $("useCamera").disabled = true;
    updatePlay();
    const sensorAsk = startSensors(); // before any await: iPhone allows the question only right after a tap
    try {
      if (state.source === "camera") await openCamera();
      await video.play();
    } catch (e) {
      msg.textContent = (state.source === "camera" ? "Cannot open the camera: " : "Cannot play video: ") + e.message;
      stop(); return;
    }
    connect();
    await sensorAsk;
    if ("requestVideoFrameCallback" in video) video.requestVideoFrameCallback(frameLoop);
    else state.timers.push(setInterval(sendFrame, 33));
    let lastCount = 0, lastDrop = 0, lastT = performance.now();
    state.timers.push(setInterval(() => {
      const now = performance.now();
      const sentNow = state.sent - lastCount, droppedNow = state.dropped - lastDrop;
      const fps = (sentNow * 1000) / (now - lastT);
      lastCount = state.sent; lastDrop = state.dropped; lastT = now;
      $("sFps").textContent = fps.toFixed(1);
      $("sDrop").textContent = state.dropped;
      adapt(sentNow, droppedNow);
      const ws = state.ws;
      if (ws && ws.readyState === 1) {
        ws.send(JSON.stringify({ type: "stats", sent_fps: Number(fps.toFixed(1)), dropped: state.dropped,
          level: state.level, quality: state.quality }));
        ws.send(JSON.stringify({ type: "ping", t: performance.now() }));
      }
    }, 2000));
    try { state.wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
  }

  function stop() {
    state.streaming = false;
    clearTimeout(state.retryTimer);
    state.timers.forEach(clearInterval); state.timers = [];
    stopSensors();
    if (state.ws) { const ws = state.ws; state.ws = null; try { ws.close(); } catch {} }
    video.pause();
    closeCamera();
    try { state.wakeLock?.release(); } catch {}
    state.wakeLock = null;
    document.querySelectorAll(".pos").forEach((b) => (b.disabled = false));
    $("file").disabled = false; $("useCamera").disabled = false;
    if (!state.replaced) setConn("idle", "off");
    updatePlay();
    refreshTaken();
  }

  playBtn.addEventListener("click", () => (state.streaming ? stop() : start()));
  // Screen off or another app/tab: the browser pauses the video and slows timers. So we
  // disconnect cleanly (the dashboard shows this camera as offline instead of a frozen picture)
  // and, when the page is visible again, play the video and reconnect at once.
  document.addEventListener("visibilitychange", async () => {
    if (!state.streaming) return;
    if (document.hidden) {
      msg.textContent = "Paused: keep this page open and the screen on.";
      const ws = state.ws;
      if (ws) { try { ws.close(); } catch {} }
      setConn("paused", "wait");
      return;
    }
    msg.textContent = "Back: reconnecting…";
    try { await video.play(); } catch {}
    if ("requestVideoFrameCallback" in video) video.requestVideoFrameCallback(frameLoop);
    state.backoff = 1000;
    connect();
    if (!state.wakeLock) {
      try { state.wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
    }
  });
  // Wake lock is released by the browser when the page is hidden; forget it so we ask again.
  navigator.wakeLock && document.addEventListener("visibilitychange", () => {
    if (document.hidden) state.wakeLock = null;
  });
})();
