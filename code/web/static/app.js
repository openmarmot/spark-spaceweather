(() => {
  const HORIZONS = {
    1: { skill: "One-hour-ahead disk forecast. Closest to Surya's pretrain task.", eta: "~1.5 min" },
    2: { skill: "Recommended. Short autoregressive rollout; still on-disk.", eta: "~3 min" },
    6: { skill: "Medium solar-disk lead. Skill falls with each rollout step.", eta: "~7 min" },
    12: { skill: "Experimental. Treat as a scenario, not a flare/Kp forecast.", eta: "~13 min" },
  };

  const CHANNELS = [
    { key: "aia_171", title: "AIA 171 Å" },
    { key: "aia_193", title: "AIA 193 Å" },
    { key: "aia_304", title: "AIA 304 Å" },
    { key: "hmi_mag", title: "HMI magnetogram" },
  ];

  const state = {
    lead: 2,
    poll: null,
    charts: {},
    auroraMap: null,
    overlay: null,
    jobId: null,
  };

  const $ = (id) => document.getElementById(id);

  const pills = $("horizon-pills");
  [1, 2, 6, 12].forEach((h) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = h === 1 ? "1 hour" : `${h} hours`;
    b.dataset.hours = h;
    b.addEventListener("click", () => selectLead(h));
    pills.appendChild(b);
  });

  function selectLead(h) {
    state.lead = h;
    pills.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", b.dataset.hours === String(h) ? "true" : "false");
    });
    $("horizon-skill").textContent = HORIZONS[h].skill;
    $("eta").textContent = `Est. ${HORIZONS[h].eta} after weights are cached.`;
  }
  selectLead(2);

  async function refreshHealth() {
    try {
      const r = await fetch("/api/health");
      const data = await r.json();
      const st = data.model?.state || "cold";
      const pill = $("model-pill");
      pill.className = `pill ${st}`;
      pill.textContent = `Surya ${st}`;
    } catch {
      $("model-pill").textContent = "Surya unreachable";
    }
  }

  function fmtTick(iso) {
    if (!iso) return "";
    const d = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : `${iso}Z`);
    if (Number.isNaN(d.getTime())) return String(iso).slice(5, 16);
    return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  }

  function destroyCharts() {
    Object.values(state.charts).forEach((c) => c.destroy());
    state.charts = {};
  }

  function chartOpts(yTitle, log = false) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { labels: { color: "#c5d0da" } } },
      scales: {
        x: { ticks: { color: "#8b9aab", maxRotation: 0, autoSkipPadding: 10 }, grid: { color: "#24303a" } },
        y: {
          type: log ? "logarithmic" : "linear",
          ticks: { color: "#8b9aab" },
          grid: { color: "#24303a" },
          title: { display: true, text: yTitle, color: "#8b9aab" },
        },
      },
    };
  }

  function line(label, data, color, extra = {}) {
    return { label, data, borderColor: color, tension: 0.25, pointRadius: 0, borderWidth: 1.6, ...extra };
  }

  function renderScales(scales) {
    const cur = scales?.current || {};
    const row = $("scale-row");
    row.innerHTML = "";
    ["R", "S", "G"].forEach((key) => {
      const block = cur[key] || {};
      const n = block.Scale == null ? "—" : String(block.Scale);
      const el = document.createElement("div");
      el.className = `scale ${key.toLowerCase()}${n === "—" ? "0" : n}`;
      el.innerHTML = `<div class="k">${key}-scale</div><div class="v">${key}${n}</div>`;
      row.appendChild(el);
    });
  }

  function listEvents(el, rows, render) {
    el.innerHTML = "";
    if (!rows || !rows.length) {
      el.innerHTML = "<li>None in the last 7 days (or fetch failed).</li>";
      return;
    }
    rows.slice(0, 8).forEach((row) => {
      const li = document.createElement("li");
      li.innerHTML = render(row);
      el.appendChild(li);
    });
  }

  function renderOvation(ovation) {
    if (!state.auroraMap) {
      state.auroraMap = L.map("aurora-map", { worldCopyJump: true }).setView([20, 0], 1);
      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: "&copy; OpenStreetMap",
        maxZoom: 5,
      }).addTo(state.auroraMap);
    }
    if (state.overlay) {
      state.auroraMap.removeLayer(state.overlay);
      state.overlay = null;
    }
    const pts = ovation?.points || [];
    if (!pts.length) return;
    const canvas = document.createElement("canvas");
    canvas.width = 360;
    canvas.height = 181;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(360, 181);
    pts.forEach(([lon, lat, val]) => {
      const x = ((lon % 360) + 360) % 360;
      const y = 90 - lat;
      if (x < 0 || x >= 360 || y < 0 || y >= 181) return;
      const t = Math.max(0, Math.min(1, val / 20));
      const p = (y * 360 + x) * 4;
      img.data[p] = Math.round(40 + 200 * t);
      img.data[p + 1] = Math.round(180 - 40 * t);
      img.data[p + 2] = Math.round(80 + 40 * t);
      img.data[p + 3] = Math.round(40 + 160 * t);
    });
    ctx.putImageData(img, 0, 0);
    state.overlay = L.imageOverlay(canvas.toDataURL(), [[-90, -180], [90, 180]], { opacity: 0.7 }).addTo(state.auroraMap);
    setTimeout(() => state.auroraMap.invalidateSize(), 80);
  }

  function renderSwpc(data) {
    $("swpc-stamp").textContent = data.fetched_utc
      ? `Fetched ${data.fetched_utc}  ·  ${Object.keys(data.errors || {}).length ? "some endpoints failed" : "all endpoints ok"}`
      : "";
    renderScales(data.scales);
    const kp = data.kp_now || {};
    $("kp-now").textContent = kp.kp == null ? "—" : Number(kp.kp).toFixed(2);
    const l1 = data.l1 || {};
    $("l1-speed").textContent = l1.speed_kms == null ? "—" : `${Math.round(l1.speed_kms)} km/s`;
    $("l1-density").textContent = l1.density_cm3 == null ? "—" : `${Number(l1.density_cm3).toFixed(1)} cm⁻³`;
    $("l1-bz").textContent = l1.bz_gsm_nt == null ? "—" : `${Number(l1.bz_gsm_nt).toFixed(1)} nT`;
    const goes = data.goes || {};
    $("goes-class").textContent = goes.xray_class || "—";
    const f107 = data.f107 || {};
    $("f107").textContent = f107.flux == null ? "—" : `${Math.round(f107.flux)} sfu`;

    destroyCharts();
    const kpRows = data.kp_forecast || [];
    if (kpRows.length) {
      state.charts.kp = new Chart($("chart-kp").getContext("2d"), {
        type: "bar",
        data: {
          labels: kpRows.map((r) => fmtTick(r.time_tag)),
          datasets: [{
            label: "Kp (SWPC)",
            data: kpRows.map((r) => r.kp),
            backgroundColor: kpRows.map((r) => (r.observed === "predicted" ? "rgba(108,180,212,0.55)" : "rgba(232,165,75,0.75)")),
          }],
        },
        options: chartOpts("Kp"),
      });
    }

    const speed = l1.speed_series || [];
    const bz = l1.bz_series || [];
    if (speed.length || bz.length) {
      const labels = (speed.length ? speed : bz).map((r) => fmtTick(r.t));
      state.charts.l1 = new Chart($("chart-l1").getContext("2d"), {
        type: "line",
        data: {
          labels,
          datasets: [
            line("Speed (km/s)", speed.map((r) => r.v), "#e8a54b", { yAxisID: "y" }),
            line("Bz GSM (nT)", bz.map((r) => r.v), "#6cb4d4", { yAxisID: "y1" }),
          ],
        },
        options: {
          ...chartOpts("km/s"),
          scales: {
            x: { ticks: { color: "#8b9aab", maxRotation: 0, autoSkipPadding: 10 }, grid: { color: "#24303a" } },
            y: { ticks: { color: "#8b9aab" }, grid: { color: "#24303a" }, title: { display: true, text: "km/s", color: "#8b9aab" } },
            y1: {
              position: "right",
              ticks: { color: "#8b9aab" },
              grid: { drawOnChartArea: false },
              title: { display: true, text: "nT", color: "#8b9aab" },
            },
          },
        },
      });
    }

    const gx = goes.series || [];
    if (gx.length) {
      state.charts.goes = new Chart($("chart-goes").getContext("2d"), {
        type: "line",
        data: {
          labels: gx.map((r) => fmtTick(r.t)),
          datasets: [line("GOES 0.1–0.8 nm", gx.map((r) => r.flux), "#ff6b35")],
        },
        options: chartOpts("W m⁻²", true),
      });
    }

    const enlil = data.enlil || {};
    const es = enlil.series || [];
    if (es.length) {
      state.charts.enlil = new Chart($("chart-enlil").getContext("2d"), {
        type: "line",
        data: {
          labels: es.map((r) => fmtTick(r.t)),
          datasets: [
            line("ENLIL Vsw (km/s)", es.map((r) => r.speed), "#6cb4d4"),
            line("ENLIL density (cm⁻³)", es.map((r) => r.density), "#8fbf7a", { yAxisID: "y1" }),
          ],
        },
        options: {
          ...chartOpts("km/s"),
          scales: {
            x: { ticks: { color: "#8b9aab", maxRotation: 0, autoSkipPadding: 10 }, grid: { color: "#24303a" } },
            y: { ticks: { color: "#8b9aab" }, grid: { color: "#24303a" }, title: { display: true, text: "km/s", color: "#8b9aab" } },
            y1: {
              position: "right",
              ticks: { color: "#8b9aab" },
              grid: { drawOnChartArea: false },
              title: { display: true, text: "cm⁻³", color: "#8b9aab" },
            },
          },
        },
      });
    }

    renderOvation(data.ovation);
    const donki = data.donki || {};
    listEvents($("donki-flares"), donki.flr, (r) => {
      const link = r.link ? `<a href="${r.link}" target="_blank" rel="noopener">${r.classType || "flare"}</a>` : (r.classType || "flare");
      return `${link}  ·  ${r.peakTime || r.beginTime || ""}  ·  ${r.sourceLocation || ""}`;
    });
    listEvents($("donki-cmes"), donki.cme, (r) => {
      const spd = r.speed ? `${r.speed} km/s` : "";
      return `${r.startTime || r.id || "CME"}  ${spd}`;
    });
    listEvents($("alerts"), data.alerts, (r) => `${r.issue_datetime || ""}  ·  ${r.headline || r.product_id}`);
    $("forecast-text").textContent = data.forecast_text || "3-day text forecast unavailable.";
  }

  async function refreshSwpc() {
    try {
      const r = await fetch("/api/swpc");
      const data = await r.json();
      renderSwpc(data);
    } catch (err) {
      $("swpc-stamp").textContent = String(err);
    }
  }

  function renderResult(data, jobId) {
    $("results").hidden = false;
    $("res-lead").textContent = `+${data.lead_hours || "?"} h`;
    $("res-meta").textContent = data.disclaimer || "";
    $("res-init").textContent = data.init_time_utc || "—";
    $("res-model").textContent = data.model || "surya-1.0";
    $("res-device").textContent = `${data.device || "cuda"} / ${data.dtype || "bfloat16"}`;
    $("res-time").textContent = data.seconds_total != null ? `${data.seconds_total}s` : "—";

    const grid = $("disk-grid");
    grid.innerHTML = "";
    const previews = data.previews || {};
    const id = jobId || state.jobId;
    CHANNELS.forEach((ch) => {
      const pred = previews[ch.key];
      if (!pred) return;
      const fig = document.createElement("figure");
      fig.className = "disk-card";
      const src = id
        ? `/api/jobs/${id}/file/${pred}`
        : `/api/latest/file/${pred}`;
      const gt = previews[`${ch.key}_gt`];
      fig.innerHTML = `
        <img alt="${ch.title} prediction" src="${src}" />
        <figcaption>${ch.title} · Surya prediction${gt ? " (GT available)" : ""}</figcaption>
      `;
      grid.appendChild(fig);
      if (gt && id) {
        const gfig = document.createElement("figure");
        gfig.className = "disk-card";
        gfig.innerHTML = `
          <img alt="${ch.title} ground truth" src="/api/jobs/${id}/file/${gt}" />
          <figcaption>${ch.title} · archive SDO ground truth</figcaption>
        `;
        grid.appendChild(gfig);
      }
    });
    if (!grid.childElementCount) {
      grid.innerHTML = "<p class='hint'>No preview PNGs. Check result.json channel names after the first run.</p>";
    }
  }

  function updateProgress(job) {
    const pct = job.progress || 0;
    $("bar-fill").style.width = `${pct}%`;
    $("progress-pct").textContent = `${pct}%`;
    const titles = {
      queued: "Waiting for the GPU…",
      running: "Surya is rolling the solar disk…",
      extracting: "Rendering AIA / HMI previews…",
      done: "Done",
    };
    $("progress-title").textContent = titles[job.status] || job.status;
    $("progress-status").textContent = `${job.lead_hours} h lead  ·  ${job.nsteps} hourly steps`;
    $("progress-log").textContent = (job.log || []).slice(-14).join("\n");
    $("progress-log").scrollTop = $("progress-log").scrollHeight;
  }

  function pollJob(id) {
    state.jobId = id;
    if (state.poll) clearInterval(state.poll);
    const tick = async () => {
      const r = await fetch(`/api/jobs/${id}`);
      const job = await r.json();
      updateProgress(job);
      if (job.status === "done") {
        clearInterval(state.poll);
        const res = await fetch(`/api/jobs/${id}/result`);
        const data = await res.json();
        $("progress-panel").hidden = true;
        $("btn-run").disabled = false;
        $("btn-smoke").disabled = false;
        renderResult(data, id);
        refreshHealth();
      } else if (job.status === "error") {
        clearInterval(state.poll);
        $("progress-title").textContent = "Run failed";
        $("progress-status").textContent = job.error || "unknown error";
        $("btn-run").disabled = false;
        $("btn-smoke").disabled = false;
        refreshHealth();
      }
    };
    tick();
    state.poll = setInterval(tick, 1500);
  }

  async function startJob(extra = {}) {
    $("btn-run").disabled = true;
    $("btn-smoke").disabled = true;
    $("progress-panel").hidden = false;
    $("results").hidden = true;
    $("progress-title").textContent = "Queued on the Spark…";
    $("progress-log").textContent = "";
    const body = {
      lead_hours: state.lead,
      start: $("start-utc").value.trim() || null,
      end: $("end-utc").value.trim() || null,
      ...extra,
    };
    try {
      const r = await fetch("/api/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const job = await r.json();
      if (!r.ok) throw new Error(job.error || "request failed");
      history.replaceState({}, "", `/j/${job.id}`);
      pollJob(job.id);
      refreshHealth();
    } catch (err) {
      $("progress-status").textContent = String(err);
      $("btn-run").disabled = false;
      $("btn-smoke").disabled = false;
    }
  }

  $("btn-run").addEventListener("click", () => startJob());
  $("btn-smoke").addEventListener("click", () => {
    selectLead(1);
    startJob({ smoke: true, start: null, end: null });
  });
  $("btn-sample").addEventListener("click", async () => {
    $("progress-panel").hidden = false;
    $("progress-title").textContent = "Loading last forecast…";
    try {
      const r = await fetch("/api/latest");
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "no forecast yet");
      $("progress-panel").hidden = true;
      if (data.job?.id) history.replaceState({}, "", `/j/${data.job.id}`);
      renderResult(data.result || data, data.job?.id);
    } catch (err) {
      $("progress-status").textContent = String(err);
    }
  });

  const path = location.pathname.match(/^\/j\/([a-f0-9]+)$/);
  if (path) {
    $("progress-panel").hidden = false;
    pollJob(path[1]);
  }

  refreshHealth();
  refreshSwpc();
  setInterval(refreshHealth, 8000);
  setInterval(refreshSwpc, 60000);
})();
