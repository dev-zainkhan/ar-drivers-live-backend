// Backup videos page: choose which video plays as which live camera, start and stop them.
// Uses GET /api/sources/videos, GET /api/status, POST and DELETE /api/sources/files, PUT /api/videos/upload.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const CAMS = ["front", "back", "left", "right"];
  let videos = [];
  let backup = {};
  const chosen = {}; // camera -> path picked in its list

  /** GET or send JSON; throws the server's message on an error. */
  async function api(method, path, body) {
    const r = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error?.message || r.statusText);
    return j;
  }

  /** Load the video list once (and after an upload). */
  async function loadVideos() {
    const j = await api("GET", "/api/sources/videos");
    videos = j.videos;
    backup = j.backup;
  }

  /** Draw one row per camera: what it is now, a video list and Start / Stop. */
  async function draw() {
    let status = {};
    try { status = (await api("GET", "/api/status")).cameras; } catch { $("msg").textContent = "Server not reachable"; return; }
    const box = $("cams");
    box.innerHTML = "";
    for (const cam of CAMS) {
      const c = status[cam] || {};
      const now = c.status !== "online" ? "offline" : c.source === "file" ? `video: ${c.video_name}` : "phone (live)";
      const pick = chosen[cam] || backup[cam] || videos[0]?.path || "";
      const row = document.createElement("div");
      row.className = "cam";
      row.innerHTML = `<div class="camtop"><b>${cam}</b><span class="pill ${c.status === "online" ? "live" : ""}">${now}</span></div>`;
      const sel = document.createElement("select");
      for (const v of videos) {
        const o = document.createElement("option");
        o.value = v.path; o.textContent = `${v.path.replace(/^videos\//, "")} (${v.size_mb} MB)`;
        o.selected = v.path === pick;
        sel.appendChild(o);
      }
      sel.onchange = () => (chosen[cam] = sel.value);
      const go = document.createElement("button");
      go.textContent = "Start"; go.className = "small";
      go.onclick = () => act(() => api("POST", "/api/sources/files", { [cam]: sel.value }), `${cam}: playing`);
      const stop = document.createElement("button");
      stop.textContent = "Stop"; stop.className = "small";
      stop.disabled = c.source !== "file";
      stop.onclick = () => act(() => api("DELETE", `/api/sources/files?camera=${cam}`), `${cam}: stopped`);
      const line = document.createElement("div");
      line.className = "camrow";
      line.append(sel, go, stop);
      row.appendChild(line);
      box.appendChild(row);
    }
  }

  /** Run one request, show the result and redraw. */
  async function act(fn, ok) {
    try { await fn(); $("msg").textContent = ok; } catch (e) { $("msg").textContent = e.message; }
    setTimeout(draw, 400);
  }

  $("startAll").onclick = () => act(() => api("POST", "/api/sources/files", {}), "Backup videos playing");
  $("stopAll").onclick = () => act(() => api("DELETE", "/api/sources/files"), "All videos stopped");

  $("upFile").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    $("upMsg").textContent = `Uploading ${f.name}…`;
    try {
      const r = await fetch(`/api/videos/upload?name=${encodeURIComponent(f.name)}&camera=${$("upCam").value}`, { method: "PUT", body: f });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error?.message || r.statusText);
      chosen[$("upCam").value] = j.path;
      $("upMsg").textContent = `Added ${j.name}. Press Start on the ${$("upCam").value} camera.`;
      await loadVideos();
      draw();
    } catch (err) { $("upMsg").textContent = "Upload failed: " + err.message; }
    e.target.value = "";
  });

  loadVideos().then(draw).catch(() => ($("msg").textContent = "Server not reachable"));
  setInterval(draw, 3000);
})();
