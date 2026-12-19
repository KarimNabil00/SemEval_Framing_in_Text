(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);

  // ---- API base: ?api=... overrides config.js ----
  const qs = new URLSearchParams(location.search);
  const API = (qs.get("api") || (window.APP_CONFIG && window.APP_CONFIG.API_BASE) || "").replace(/\/+$/, "");

  const SAMPLE = {
    title: "City council weighs new rules to speed up housing construction",
    text: [
      "The city council voted 6-3 on Tuesday to advance a proposal that would allow apartment buildings near transit stations without a separate zoning hearing, a change supporters say could add thousands of homes over the next decade.",
      "Developers argue that years of permitting delays have pushed construction costs higher, and that the new rules would lower prices for renters by increasing supply. A local economist estimated the plan could generate hundreds of millions in new tax revenue.",
      "Opponents, including several neighborhood associations, said the change would strip residents of a voice in decisions that affect their streets. \"This is about who gets to decide what our community looks like,\" one resident told the council.",
      "A poll released last week found that a majority of residents support building more housing, though support dropped sharply when respondents were asked about taller buildings on their own block.",
      "The proposal now goes to the state housing agency, which must confirm that it complies with state law before the council takes a final vote next month."
    ].join("\n\n"),
  };

  let labelInfo = {};          // id -> {name, description}
  let labelIds = [];           // order from the API
  const hueOf = (id) => ((labelIds.indexOf(id) * 5) % 14) * (360 / 14) + 8;
  const nameOf = (id) => (labelInfo[id] && labelInfo[id].name) || id.replace(/_/g, " ");
  const pct = (x) => Math.round(x * 100) + "%";

  async function api(path, opts = {}) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 90000);
    try {
      const res = await fetch(API + path, { ...opts, signal: ctl.signal });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `Server returned ${res.status}.`);
      return data;
    } catch (e) {
      if (e.name === "AbortError") throw new Error("The server took too long to answer. Try a shorter text.");
      if (e instanceof TypeError) throw new Error(`Cannot reach the server${API ? " at " + API : ""}. Check that the backend is running and its port is public.`);
      throw e;
    } finally { clearTimeout(timer); }
  }

  // ---- status + banner ----
  let pollTimer = null;
  async function refreshHealth() {
    const st = $("status"), banner = $("banner");
    try {
      const h = await api("/api/health");
      const map = {
        ready: ["ok", "Model ready"],
        demo: ["warn", "Demo mode"],
        loading: ["warn", "Model loading…"],
        failed: ["bad", "Model unavailable, using fallback"],
      };
      let [cls, text] = map[h.model_state] || ["warn", h.model_state];
      if (h.model_state === "ready" && !h.model_enabled) { cls = "bad"; text = "Model switched off, using fallback"; }
      st.className = "status " + cls; st.textContent = text;
      if (h.model_state === "demo") {
        banner.hidden = false;
        banner.textContent = "The trained model is not connected yet. Results below come from a simple keyword heuristic so you can try the interface.";
      } else banner.hidden = true;
      clearTimeout(pollTimer);
      if (h.model_state === "loading") pollTimer = setTimeout(refreshHealth, 4000);
    } catch (e) {
      st.className = "status bad"; st.textContent = "Server unreachable";
      banner.hidden = false; banner.textContent = e.message;
    }
  }

  async function loadLabels() {
    try {
      const list = await api("/api/labels");
      labelIds = list.map((l) => l.id);
      list.forEach((l) => (labelInfo[l.id] = l));
    } catch (_) { /* names fall back to the ids */ }
  }

  // ---- rendering ----
  function chip(id, extra, tag = "span") {
    const el = document.createElement(tag);
    el.className = "chip";
    el.style.setProperty("--h", hueOf(id));
    el.textContent = nameOf(id);
    if (labelInfo[id]) el.title = labelInfo[id].description;
    if (extra != null) { const b = document.createElement("b"); b.textContent = extra; el.append(b); }
    return el;
  }

  function render(data) {
    $("meta").textContent =
      `${data.paragraphs.length} paragraph${data.paragraphs.length === 1 ? "" : "s"} · ` +
      `${data.engine === "transformer" ? "trained model" : data.engine === "tfidf" ? "TF-IDF fallback" : "keyword heuristic"} · ` +
      `${data.latency_ms} ms${data.cached ? " (cached)" : ""}`;

    if (data.degraded) {
      const b = $("banner"); b.hidden = false;
      b.textContent = `The main model did not answer, so this result comes from a fallback engine (${data.engine}). Accuracy is lower.`;
    }

    // Summary: frames by number of paragraphs that express them.
    const counts = {};
    data.paragraphs.forEach((p) => p.predicted.forEach((l) => (counts[l] = (counts[l] || 0) + 1)));
    const summary = $("summary"); summary.replaceChildren();
    const frameless = data.paragraphs.filter((p) => p.frameless).length;
    Object.entries(counts).sort((a, b) => b[1] - a[1]).forEach(([id, n]) => {
      const c = chip(id, n, "button");
      c.type = "button"; c.setAttribute("aria-pressed", "false");
      c.addEventListener("click", () => toggleFilter(id, c));
      summary.append(c);
    });
    if (frameless) {
      const s = document.createElement("span"); s.className = "chip";
      s.style.setProperty("--h", 220); s.textContent = "No framing";
      const b = document.createElement("b"); b.textContent = frameless; s.append(b); summary.append(s);
    }

    const paras = $("paras"); paras.replaceChildren();
    data.paragraphs.forEach((p) => {
      const row = document.createElement("article");
      row.className = "para" + (p.frameless ? " none" : "");
      row.dataset.labels = p.predicted.join(" ");

      const body = document.createElement("p"); body.className = "body"; body.textContent = p.text;
      const top = p.predicted[0] || p.frames[0].label;
      body.style.setProperty("--h", p.frameless ? 0 : hueOf(top));

      const notes = document.createElement("div"); notes.className = "notes";
      if (p.frameless) {
        const n = document.createElement("p"); n.className = "none-note"; n.textContent = "No framing detected."; notes.append(n);
      } else {
        const wrap = document.createElement("div"); wrap.className = "chips";
        p.frames.filter((f) => f.predicted).forEach((f) => wrap.append(chip(f.label, pct(f.prob))));
        notes.append(wrap);
      }
      const det = document.createElement("details");
      const sum = document.createElement("summary"); sum.textContent = "All 14 scores"; det.append(sum);
      const ul = document.createElement("ul"); ul.className = "bars";
      p.frames.forEach((f) => {
        const li = document.createElement("li"); li.style.setProperty("--h", hueOf(f.label));
        const nm = document.createElement("span"); nm.className = "name"; nm.textContent = nameOf(f.label) + (f.predicted ? " (predicted)" : "");
        const tr = document.createElement("span"); tr.className = "track";
        const fl = document.createElement("span"); fl.className = "fill"; fl.style.width = f.prob * 100 + "%";
        const tk = document.createElement("span"); tk.className = "tick"; tk.style.left = f.threshold * 100 + "%"; tk.title = "Decision threshold " + f.threshold;
        tr.append(fl, tk);
        const pc = document.createElement("span"); pc.className = "pct"; pc.textContent = pct(f.prob);
        li.append(nm, tr, pc); ul.append(li);
      });
      det.append(ul); notes.append(det);
      row.append(body, notes); paras.append(row);
    });
  }

  let active = null;
  function toggleFilter(id, btn) {
    const on = active !== id;
    document.querySelectorAll("#summary button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    active = on ? id : null;
    if (on) btn.setAttribute("aria-pressed", "true");
    document.querySelectorAll(".para").forEach((r) =>
      r.classList.toggle("dim", on && !r.dataset.labels.split(" ").includes(id)));
  }

  // ---- actions ----
  const showError = (m) => { const e = $("error"); e.hidden = !m; e.textContent = m || ""; };
  function updateCount() {
    const t = $("text").value;
    const n = t.trim() ? t.split(/\n\s*\n/).filter((s) => s.trim()).length : 0;
    $("count").textContent = t.length ? `${t.length.toLocaleString()} characters · about ${n} paragraph${n === 1 ? "" : "s"}` : "";
  }

  async function analyze() {
    showError("");
    const text = $("text").value;
    if (!text.trim()) { showError("Paste an article first."); $("text").focus(); return; }
    const btn = $("analyze"); btn.disabled = true; btn.textContent = "Analyzing…";
    try {
      const data = await api("/api/analyze", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, title: $("title").value }),
      });
      active = null; render(data);
      $("input-view").hidden = true; $("result-view").hidden = false;
      $("result-h").scrollIntoView({ block: "start" });
      refreshHealth().then(() => { if (data.degraded) { $("banner").hidden = false; } });
    } catch (e) { showError(e.message); }
    finally { btn.disabled = false; btn.textContent = "Analyze framing"; }
  }

  $("analyze").addEventListener("click", analyze);
  $("text").addEventListener("input", updateCount);
  $("text").addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") analyze(); });
  $("sample").addEventListener("click", () => { $("title").value = SAMPLE.title; $("text").value = SAMPLE.text; updateCount(); });
  $("back").addEventListener("click", () => { $("result-view").hidden = true; $("input-view").hidden = false; $("text").focus(); });

  loadLabels().then(refreshHealth);
})();
