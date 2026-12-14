// VidNotes web UI: live progress over Server-Sent Events, chunked resumable uploads,
// transcript jump-to-time, elapsed timers and confirmations. No dependencies.
(() => {
  "use strict";
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  // --- confirmations -------------------------------------------------------
  document.addEventListener("submit", (e) => {
    const msg = e.target.dataset.confirm;
    if (msg && !confirm(msg)) {
      e.preventDefault();
      return;
    }
    // Windows can't delete a file the page is still playing: let go of it before submitting.
    const player = $("#player");
    if (player && "releaseAudio" in e.target.dataset) {
      player.pause();
      player.removeAttribute("src");
      player.load();
    }
  });

  // --- elapsed timers ------------------------------------------------------
  function tick() {
    for (const el of $$("[data-since]")) {
      const s = Math.max(0, Math.floor((Date.now() - Date.parse(el.dataset.since)) / 1000));
      el.textContent = `${Math.floor(s / 60)}m ${s % 60}s elapsed`;
    }
  }
  tick();
  setInterval(tick, 1000);

  // --- live updates ----------------------------------------------------------
  const page = document.body.dataset.page;
  let reloadTimer = null;
  function reloadSoon() {
    clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => location.reload(), 400);
  }
  if (["notes", "jobs", "job"].includes(page) && "EventSource" in window) {
    const watched = $("[data-watch-job]")?.dataset.watchJob;
    const source = new EventSource("/api/events");
    const onEvent = (ev) => {
      const d = JSON.parse(ev.data);
      if (page === "job" && String(d.job_id) !== watched) return;
      if (ev.type === "progress") {
        for (const el of $$(`[data-progress-job="${d.job_id}"]`)) {
          if (d.progress_pct != null) { const bar = $(".bar span", el); if (bar) bar.style.width = `${d.progress_pct}%`; }
        }
        if (d.message) {
          const text = page === "job" ? $("[data-progress-text]") : $(`[data-progress-job="${d.job_id}"] [data-progress-text]`);
          if (text) text.textContent = page === "job" ? d.message : `${d.label} — ${d.message}`;
        }
        if (d.message && d.message.startsWith("worker restarted")) reloadSoon();
        return;
      }
      if (page === "notes" && !["done", "error_terminal"].includes(ev.type)) return;
      reloadSoon();
    };
    for (const name of ["stage_start", "stage_complete", "progress", "done", "error_terminal"]) source.addEventListener(name, onEvent);
  }

  // --- transcript ------------------------------------------------------------
  const player = $("#player");
  for (const btn of $$(".jump")) {
    btn.addEventListener("click", () => {
      if (!player) return;
      player.currentTime = parseFloat(btn.dataset.start);
      player.play();
    });
  }
  if (player) {
    const lines = $$(".transcript .line");
    player.addEventListener("timeupdate", () => {
      const t = player.currentTime;
      for (const line of lines) {
        const on = t >= parseFloat(line.dataset.start) && t < parseFloat(line.dataset.end) && (t > 0 || !player.paused);
        line.classList.toggle("current", on);
      }
    });
  }

  // --- settings: refresh while model downloads run --------------------------
  if (page === "settings") {
    const poll = async () => {
      try {
        const r = await fetch("/api/models");
        const { tasks } = await r.json();
        const running = Object.values(tasks).some((t) => !t.error);
        // Refresh while a download or import runs so its progress shows, and once more when it ends.
        if (running) { sessionStorage.setItem("vn-downloading", "1"); setTimeout(() => location.reload(), 3000); }
        else if (sessionStorage.getItem("vn-downloading")) { sessionStorage.removeItem("vn-downloading"); location.reload(); }
      } catch { setTimeout(poll, 3000); }
    };
    poll();
  }

  // --- uploads -----------------------------------------------------------------
  const drop = $("#drop");
  if (!drop) return;
  const input = $("#files");
  const start = $("#upload-start");
  const list = $("#uploads");
  let files = [];

  function setFiles(next) {
    files = Array.from(next).filter((f) => f.size > 0);
    list.innerHTML = "";
    for (const f of files) {
      const li = document.createElement("li");
      li.innerHTML = `<span class="name"></span><div class="bar"><span style="width:0%"></span></div><span class="status">Ready · ${(f.size / 1048576).toFixed(1)} MB</span>`;
      $(".name", li).textContent = f.name;
      list.appendChild(li);
      f.row = li;
    }
    start.disabled = files.length === 0 || start.dataset.blocked === "1";
  }
  input.addEventListener("change", () => setFiles(input.files));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); setFiles(e.dataTransfer.files); });

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  async function json(url, opts) {
    const r = await fetch(url, opts);
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(body.detail || `HTTP ${r.status}`), { status: r.status });
    return body;
  }

  async function upload(file, title, model) {
    const row = file.row;
    const bar = $(".bar span", row);
    const status = $(".status", row);
    const session = await json("/api/uploads", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, total_size: file.size, title, whisper_model: model }),
    });
    let offset = 0;
    let failures = 0;
    while (offset < file.size) {
      const end = Math.min(file.size, offset + session.chunk_size);
      try {
        const r = await json(`/api/uploads/${session.session_id}?offset=${offset}`, { method: "PUT", body: file.slice(offset, end) });
        offset = r.received_bytes;
        failures = 0;
      } catch (err) {
        if (++failures > 6) throw err;
        status.textContent = `Connection problem, retrying (${failures})…`;
        await sleep(1000 * 2 ** Math.min(failures, 4));
        try { offset = (await json(`/api/uploads/${session.session_id}`)).received_bytes; } catch { /* keep offset */ }
        continue;
      }
      const pct = (offset / file.size) * 100;
      bar.style.width = `${pct}%`;
      status.textContent = `Uploading ${pct.toFixed(0)}%`;
    }
    const done = await json(`/api/uploads/${session.session_id}/complete`, { method: "POST" });
    status.innerHTML = `Queued · <a href="/jobs/${done.job_id}">job ${done.job_id}</a>`;
    return done.job_id;
  }

  start.addEventListener("click", async () => {
    start.disabled = true;
    const title = files.length === 1 ? $("#upload-title").value.trim() : "";
    const model = $("#upload-model").value;
    const ids = [];
    for (const f of files) {
      try { ids.push(await upload(f, title || null, model)); }
      catch (err) { $(".status", f.row).textContent = `Failed: ${err.message}`; }
    }
    if (ids.length === 1 && files.length === 1) location.href = `/jobs/${ids[0]}`;
    else if (ids.length) location.href = "/jobs";
    else start.disabled = false;
  });
})();
