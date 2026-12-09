// Jarvis HUD: the browser side. Everything real happens in jarvisd; this page shows its state and sends commands.
(() => {
  const $ = (id) => document.getElementById(id);
  const core = $("core"), coreLabel = $("core-label"), link = $("link");
  const log = $("log"), toast = $("toast");
  const LABELS = { idle: "STANDBY", listening: "LISTENING", transcribing: "TRANSCRIBING", thinking: "THINKING",
                   speaking: "SPEAKING", error: "FAULT" };
  let state = "idle", online = false, muted = false;

  // ---- boot loader --------------------------------------------------------------------------------------------
  const bootFill = $("boot-fill"), bootLine = $("boot-line");
  const bootSteps = ["Establishing link with jarvisd…", "Calibrating microphone…", "Loading modules…", "Systems nominal, sir."];
  let bootIndex = 0;
  const bootTick = setInterval(() => {
    bootIndex = Math.min(bootIndex + 1, bootSteps.length - 1);
    bootLine.textContent = bootSteps[bootIndex];
    bootFill.style.width = `${Math.min(95, 8 + bootIndex * 30)}%`;
  }, 650);
  const finishBoot = () => {
    clearInterval(bootTick);
    bootFill.style.width = "100%";
    bootLine.textContent = online ? bootSteps[3] : "jarvisd is offline. Start Claude Code in the Jarvis folder.";
    setTimeout(() => $("boot").classList.add("done"), 500);
  };

  // ---- helpers ------------------------------------------------------------------------------------------------
  const api = async (method, path, body) => {
    const res = await fetch(path, {
      method, headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    let data = {};
    try { data = await res.json(); } catch (_) { /* empty body */ }
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  };
  const say = (text, kind = "sys") => {
    const li = document.createElement("li");
    li.className = kind;
    const t = document.createElement("time");
    t.textContent = new Date().toLocaleTimeString();
    li.append(t, document.createTextNode(text));
    log.prepend(li);
    while (log.children.length > 80) log.lastChild.remove();
  };
  const flash = (text) => {
    toast.textContent = text;
    toast.classList.remove("show");
    void toast.offsetWidth;
    toast.classList.add("show");
  };
  const setState = (next) => {
    state = next;
    core.dataset.state = next;
    coreLabel.textContent = LABELS[next] || next.toUpperCase();
    $("s-state").textContent = next;
  };
  const setOnline = (on) => {
    online = on;
    link.classList.toggle("on", on);
    link.querySelector("span").textContent = on ? "linked" : "offline";
  };

  // ---- clock --------------------------------------------------------------------------------------------------
  setInterval(() => { $("clock").textContent = new Date().toLocaleTimeString(); }, 1000);
  $("clock").textContent = new Date().toLocaleTimeString();

  // ---- waveform -----------------------------------------------------------------------------------------------
  const canvas = $("wave"), ctx = canvas.getContext("2d");
  let level = 0, target = 0;
  const onLevel = (v) => { target = Math.max(0, Math.min(1, v)); };
  const draw = (t) => {
    level += (target - level) * 0.25;
    target *= 0.9;
    const w = canvas.width, h = canvas.height, mid = h / 2;
    ctx.clearRect(0, 0, w, h);
    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, "#00e5ff"); grad.addColorStop(0.5, "#ff2bd6"); grad.addColorStop(1, "#ffb020");
    ctx.strokeStyle = grad; ctx.lineWidth = 2; ctx.shadowColor = "#00e5ff"; ctx.shadowBlur = 10;
    ctx.beginPath();
    const amp = 6 + level * (mid - 8);
    for (let x = 0; x <= w; x += 4) {
      const k = x / w;
      const y = mid + Math.sin(k * 14 + t / 220) * amp * Math.sin(k * Math.PI) + Math.sin(k * 40 - t / 140) * 2;
      x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    $("mic-bar").style.width = `${Math.round(level * 100)}%`;
    core.style.setProperty("--lvl", level.toFixed(3));
    requestAnimationFrame(draw);
  };
  requestAnimationFrame(draw);

  // The core leans toward the pointer, and a click on it toggles Talk.
  core.addEventListener("pointermove", (e) => {
    const r = core.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width - 0.5;
    const y = (e.clientY - r.top) / r.height - 0.5;
    core.style.setProperty("--ty", `${(x * 16).toFixed(1)}deg`);
    core.style.setProperty("--tx", `${(-y * 16).toFixed(1)}deg`);
  });
  core.addEventListener("pointerleave", () => {
    core.style.setProperty("--tx", "0deg");
    core.style.setProperty("--ty", "0deg");
  });
  $("orb").addEventListener("click", (e) => {
    e.stopPropagation();
    $("btn-talk").click();
  });

  // ---- live event stream --------------------------------------------------------------------------------------
  const renderFeatures = (view) => {
    muted = !!view.muted;
    $("btn-mute").classList.toggle("active", muted);
    $("btn-mute").textContent = muted ? "Unmute" : "Mute";
    const list = $("features");
    list.replaceChildren();
    (view.features || []).forEach((f) => {
      const li = document.createElement("li");
      const label = document.createElement("div");
      const strong = document.createElement("strong");
      strong.textContent = f.label || f.id;
      const small = document.createElement("small");
      small.textContent = f.description || "";
      label.append(strong, small);
      const sw = document.createElement("button");
      sw.className = "switch";
      sw.setAttribute("role", "switch");
      sw.setAttribute("aria-label", `${f.label || f.id}`);
      sw.setAttribute("aria-checked", String(!!f.enabled));
      sw.title = `Turn ${f.label || f.id} ${f.enabled ? "off" : "on"}`;
      sw.onclick = async () => {
        try {
          await api("PUT", "/api/features", { id: f.id, enabled: !f.enabled });
          flash(`${f.label || f.id} ${f.enabled ? "off" : "on"}`);
        } catch (err) { flash(err.message); }
      };
      li.append(label, sw);
      list.append(li);
    });
    if (!list.children.length) list.innerHTML = '<li class="muted">No modules reported.</li>';
  };

  // ---- command progress: one card per command, from heard to answered and spoken --------------------------
  const jobs = [];
  const jobsEl = $("jobs");
  const MAX_JOBS = 12;
  const clock0 = () => new Date().toLocaleTimeString();
  const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`);
  const STATUS = { queued: "queued", running: "working", done: "answered", error: "failed" };
  const newJob = (text, source) => {
    const job = { text, source, status: "queued", steps: [], answer: "", started: Date.now() };
    job.addStep = (label, cls = "") => job.steps.push({ label, cls, at: clock0() });
    dismissed = false;
    jobs.unshift(job);
    job.addStep(source === "claude" ? "started from the Claude session" : "heard");
    if (jobs.length > MAX_JOBS) jobs.pop();
    renderJobs();
    return job;
  };
  // Commands run one at a time, so a turn belongs to the oldest job still waiting for its turn.
  const waiting = () => [...jobs].reverse().find((j) => j.status === "queued");
  const working = () => jobs.find((j) => j.status === "running");
  // The progress window opens while work is running and closes itself a few seconds after the last command ends.
  const execEl = $("exec");
  let dismissed = false, hideTimer = null;
  const updateExec = () => {
    const active = jobs.some((j) => j.status === "queued" || j.status === "running");
    if (active) {
      clearTimeout(hideTimer);
      hideTimer = null;
      if (!dismissed) { execEl.classList.remove("closing"); execEl.hidden = false; }
      return;
    }
    if (!execEl.hidden && !hideTimer) {
      hideTimer = setTimeout(() => {
        hideTimer = null;
        if (jobs.some((j) => j.status === "queued" || j.status === "running")) return;
        execEl.classList.add("closing");
        setTimeout(() => { execEl.hidden = true; execEl.classList.remove("closing"); }, 400);
      }, 8000);
    }
  };
  $("exec-close").onclick = () => {
    dismissed = true;
    clearTimeout(hideTimer);
    hideTimer = null;
    execEl.hidden = true;
  };
  const renderJobs = () => {
    if (!jobs.length) { jobsEl.replaceChildren(); updateExec(); return; }
    jobsEl.replaceChildren(...jobs.slice(0, 3).map((job) => {
      const card = document.createElement("article");
      card.className = `job ${job.status}`;
      const head = document.createElement("div");
      head.className = "job-head";
      const input = document.createElement("div");
      input.className = "job-input";
      const small = document.createElement("small");
      small.textContent = `you · ${job.source}`;
      input.append(small, document.createTextNode(job.text));
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = STATUS[job.status] || job.status;
      head.append(input, pill);
      const run = document.createElement("div");
      run.className = "bar-run";
      run.append(document.createElement("i"));
      const steps = document.createElement("ol");
      steps.className = "steps";
      job.steps.forEach((s) => {
        const li = document.createElement("li");
        if (s.cls) li.className = s.cls;
        const t = document.createElement("span");
        t.className = "t";
        t.textContent = `${s.at} `;
        li.append(t, document.createTextNode(s.label));
        steps.append(li);
      });
      card.append(head, run, steps);
      if (job.answer) {
        const det = document.createElement("details");
        det.className = "answer";
        det.open = true;
        const sum = document.createElement("summary");
        sum.textContent = "Output";
        const body = document.createElement("div");
        body.textContent = job.answer;
        det.append(sum, body);
        card.append(det);
      }
      return card;
    }));
    updateExec();
  };
  const track = (ev) => {
    const d = ev.data || {};
    switch (ev.type) {
      case "voice.prompt": {
        const text = String(d.text || "").trim();
        if (!text) break;
        const source = d.source === "hud" ? "hud" : d.source || "voice";
        newJob(text, source);
        break;
      }
      case "turn.start": {
        let job = waiting();
        if (!job && !working()) {
          const prompt = String(d.prompt || "").replace(/^🎙\s*/, "").split("\n\n")[0].trim();
          if (!prompt) break;
          job = newJob(prompt, "claude");
        }
        if (!job) break;
        job.status = "running";
        job.addStep("submitted to Claude", "ok");
        break;
      }
      case "tool.pre": {
        const job = working();
        if (!job) break;
        job.addStep(`running ${String(d.tool || "tool")}…`);
        break;
      }
      case "tool.post": {
        const job = working();
        if (!job) break;
        const tool = String(d.tool || "tool");
        const label = `${tool} finished in ${fmtMs(Number(d.duration_ms || 0))}`;
        job.addStep(label, d.is_error ? "bad" : "ok");
        break;
      }
      case "turn.end": {
        const job = working() || waiting();
        if (!job) break;
        const ok = !d.reason || d.reason === "answer";
        job.answer = String(d.answer || "").split("\n\n**Spoken")[0].trim();
        job.status = ok ? "done" : "error";
        job.addStep(ok ? `answered in ${fmtMs(Number(d.duration_ms || 0))}` : `stopped: ${d.reason}`, ok ? "ok" : "bad");
        renderJobs();
        return;
      }
      case "speech.spoken": {
        const job = [...jobs].find((j) => j.status === "done" && !j.spoken);
        if (job) { job.spoken = true; job.addStep("spoken aloud", "ok"); }
        break;
      }
      case "state.change":
        if (d.state === "error" && d.reason) {
          const job = working() || waiting();
          if (job) { job.status = "error"; job.addStep(`fault: ${d.reason}`, "bad"); }
        }
        break;
      default:
        return;
    }
    renderJobs();
  };

  const handle = (ev) => {
    track(ev);
    const d = ev.data || {};
    switch (ev.type) {
      case "state.change":
        setState(d.state || "idle");
        if (d.state === "error" && d.reason) { say(`Fault: ${d.reason}`, "sys"); flash(d.reason); }
        break;
      case "audio.level":
        onLevel(Number(d.level ?? d.rms ?? 0) * 4);
        break;
      case "voice.prompt":
        if (d.text) say(d.text, "you");
        break;
      case "turn.start":
        if (d.prompt && !String(d.prompt).startsWith("🎙")) say(String(d.prompt).replace(/^🎙\s*/, ""), "you");
        setState("thinking");
        break;
      case "turn.end":
        if (d.answer) say(String(d.answer).split("\n\n**Spoken")[0].trim(), "jarvis");
        if (d.reason && d.reason !== "answer") say(`Turn ended: ${d.reason}`);
        break;
      case "speech.spoken":
        $("s-spoken").textContent = (d.text || "").slice(0, 80);
        break;
      case "ui.toast":
        if (d.text) { flash(d.text); say(d.text); }
        break;
      case "features.changed":
        renderFeatures(d);
        break;
      default:
        break;
    }
  };

  const streamOnce = () => new Promise((resolve) => {
    const es = new EventSource("/api/stream");
    es.onmessage = (m) => { try { handle(JSON.parse(m.data)); } catch (_) { /* ignore a bad line */ } };
    es.addEventListener("offline", () => { es.close(); resolve(); });
    es.onerror = () => { es.close(); resolve(); };
    setOnline(true);
  });
  const streamForever = async () => {
    for (;;) {
      await streamOnce();
      setOnline(false);
      setState("error");
      await new Promise((r) => setTimeout(r, 2500));
      refresh();
    }
  };

  // ---- status panel -------------------------------------------------------------------------------------------
  const fmtUptime = (s) => `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m ${s % 60}s`;
  const refresh = async () => {
    try {
      const h = await api("GET", "/api/health");
      setOnline(true);
      $("s-state").textContent = h.state || "—";
      setState(h.state || "idle");
      $("s-uptime").textContent = fmtUptime(h.uptime_s || 0);
      $("s-sessions").textContent = String(h.sessions ?? 0);
      $("s-key").textContent = h.key_present ? "present" : "missing";
      const w = h.wake || {};
      $("s-wake").textContent = w.running ? `listening (peak ${w.peak ?? 0})` : "stopped";
      $("s-aec").textContent = h.aec && h.aec.on ? "on" : "off";
      if (h.last_spoken) $("s-spoken").textContent = String(h.last_spoken).slice(0, 80);
    } catch (_) {
      setOnline(false);
      setState("error");
      $("s-state").textContent = "offline";
    }
  };
  const loadPanels = async () => {
    try {
      const f = await api("GET", "/api/features");
      renderFeatures(f);
    } catch (_) { /* the stream's offline path already says so */ }
    try {
      const b = await api("GET", "/api/panel/briefing");
      const brief = b.briefing || {};
      const lines = [b.line1 || ""];
      if (brief.next_task) lines.push(`Next: ${brief.next_task.title || JSON.stringify(brief.next_task)}`);
      (brief.overdue || []).forEach((t) => lines.push(`Overdue: ${t.title || JSON.stringify(t)}`));
      (brief.notifications || []).forEach((n) => lines.push(`• ${n.text || JSON.stringify(n)}`));
      $("briefing").textContent = lines.filter(Boolean).join("\n") || "No material update.";
    } catch (err) {
      $("briefing").textContent = `Briefing unavailable: ${err.message}`;
    }
  };

  // ---- controls -----------------------------------------------------------------------------------------------
  const send = async (text) => {
    const clean = text.trim();
    if (!clean) return;
    try {
      await api("POST", "/api/command", { text: clean });
      say(clean, "you");
      setState("thinking");
    } catch (err) { flash(err.message); say(`Could not send: ${err.message}`); }
  };
  $("cmd").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("cmd-text");
    send(input.value);
    input.value = "";
  });
  $("btn-talk").onclick = async () => {
    try { await api("POST", "/api/talk", { action: "toggle" }); flash("Talk toggled"); }
    catch (err) { flash(err.message); }
  };
  $("btn-stop").onclick = async () => {
    try { await api("POST", "/api/stop", {}); flash("Stopped"); }
    catch (err) { flash(err.message); }
  };
  $("btn-mute").onclick = async () => {
    try { await api("POST", "/api/mute", { on: !muted }); }
    catch (err) { flash(err.message); }
  };

  // Dictation in this browser (Chrome/Edge); the transcript is sent as a normal command.
  const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
  const micBtn = $("btn-mic");
  if (!Speech) {
    micBtn.disabled = true;
    micBtn.title = "This browser has no speech recognition; use Chrome or Edge";
  } else {
    const rec = new Speech();
    rec.lang = "en-US";
    rec.interimResults = true;
    rec.continuous = false;
    let active = false;
    rec.onresult = (e) => {
      const r = e.results[e.results.length - 1];
      $("cmd-text").value = r[0].transcript;
      if (r.isFinal) { send(r[0].transcript); $("cmd-text").value = ""; }
    };
    rec.onend = () => { active = false; micBtn.classList.remove("active"); };
    rec.onerror = (e) => { flash(`Microphone: ${e.error}`); active = false; micBtn.classList.remove("active"); };
    micBtn.onclick = () => {
      if (active) { rec.stop(); return; }
      active = true;
      micBtn.classList.add("active");
      try { rec.start(); } catch (_) { active = false; micBtn.classList.remove("active"); }
    };
  }

  // Keyboard: "/" focuses the command line.
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && document.activeElement !== $("cmd-text")) { e.preventDefault(); $("cmd-text").focus(); }
  });

  // ---- start --------------------------------------------------------------------------------------------------
  (async () => {
    await refresh();
    await loadPanels();
    finishBoot();
    setInterval(refresh, 15000);
    streamForever();
  })();
})();
