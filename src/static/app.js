// Lightweight dashboard helpers. Exposed under window.PMBot.
(function () {
  const PMBot = {};
  let pnlChart = null;
  const POLLERS = [];
  let lastPollOk = 0;

  function fmt(n, digits = 2) {
    if (n === null || n === undefined || Number.isNaN(n)) return "—";
    if (typeof n !== "number") return String(n);
    return n.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }
  function fmtPct(n, digits = 2) {
    if (n === null || n === undefined || Number.isNaN(n)) return "—";
    return (n * 100).toFixed(digits) + "%";
  }
  function pnlClass(n) { return n > 0 ? "pos" : n < 0 ? "neg" : ""; }
  function fmtDate(s) {
    if (!s) return "—";
    try {
      // Backend stores naive datetimes already in the configured local timezone
      // (default America/New_York). Parse as-is so the browser doesn't shift them.
      return new Date(s).toLocaleString();
    } catch (_) { return s; }
  }

  function flash(msg, isError) {
    const stack = document.getElementById("flash-stack");
    if (!stack) return;
    const node = document.createElement("div");
    node.className = "flash" + (isError ? " error" : "");
    const body = document.createElement("div");
    body.className = "body";
    body.textContent = msg;
    const close = document.createElement("button");
    close.className = "close";
    close.type = "button";
    close.setAttribute("aria-label", "Dismiss");
    close.textContent = "×";
    close.addEventListener("click", () => node.remove());
    node.append(body, close);
    stack.appendChild(node);
    // Errors stay until dismissed; success auto-clears.
    if (!isError) setTimeout(() => node.remove(), 6000);
    // Cap stack at 5 to avoid runaway pileup.
    while (stack.children.length > 5) stack.firstChild.remove();
  }

  function emptyRow(cols, msg) {
    return `<tr><td colspan="${cols}" class="empty">${msg}</td></tr>`;
  }

  function setCount(captionId, shown, total) {
    const el = document.getElementById(captionId);
    if (!el) return;
    el.textContent = (total !== undefined && total !== shown)
      ? `Showing ${shown} of ${total}`
      : `${shown} row${shown === 1 ? "" : "s"}`;
  }

  PMBot.fmt = fmt;
  PMBot.fmtPct = fmtPct;

  const POLLER_BY_URL = new Map();
  let consecutiveFails = 0;

  function setConnBanner(show) {
    const el = document.getElementById("conn-banner");
    if (el) el.hidden = !show;
  }

  PMBot.pollEndpoint = function (url, renderer, intervalMs) {
    async function tick() {
      if (document.hidden) return;
      try {
        const r = await fetch(url, { credentials: "same-origin" });
        if (!r.ok) throw new Error("HTTP " + r.status);
        const data = await r.json();
        renderer(data);
        lastPollOk = Date.now();
        consecutiveFails = 0;
        setConnBanner(false);
      } catch (e) {
        consecutiveFails++;
        if (consecutiveFails >= 3) setConnBanner(true);
        console.warn("poll", url, e);
      }
    }
    tick();
    const handle = setInterval(tick, intervalMs);
    POLLERS.push(handle);
    POLLER_BY_URL.set(url, tick); // expose for re-trigger after a control click
  };

  // Map control endpoints → polling endpoints that should refresh immediately.
  const ACTION_REFRESH = {
    "/api/run-scan": ["/api/markets", "/api/status"],
    "/api/run-research": ["/api/research", "/api/status"],
    "/api/run-prediction": ["/api/predictions", "/api/status"],
    "/api/run-cycle": ["/api/account", "/api/markets", "/api/predictions", "/api/status"],
    "/api/pause": ["/api/status"],
    "/api/resume": ["/api/status"],
    "/api/kill-switch": ["/api/status"],
    "/api/clear-kill-switch": ["/api/status"],
    "/api/close-duplicates": ["/api/positions?status=open", "/api/watchlist/active", "/api/account"],
  };

  function refreshAfter(actionUrl) {
    const urls = ACTION_REFRESH[actionUrl] || [];
    urls.forEach((u) => {
      const ticker = POLLER_BY_URL.get(u);
      if (ticker) setTimeout(ticker, 250);
    });
  }

  // Live status pill: green when polled within 15s, stale red after 30s
  function startLivePill() {
    const pill = document.getElementById("live-pill");
    if (!pill) return;
    setInterval(() => {
      if (!lastPollOk) { pill.textContent = "Connecting…"; pill.className = "live-pill"; return; }
      const ageSec = Math.floor((Date.now() - lastPollOk) / 1000);
      if (ageSec > 30) { pill.textContent = `Stale · ${ageSec}s`; pill.className = "live-pill stale"; }
      else { pill.textContent = `Live · ${ageSec}s ago`; pill.className = "live-pill ok"; }
    }, 1000);
  }

  PMBot.bindControls = function () {
    document.querySelectorAll("[data-action]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const confirmMsg = btn.dataset.confirm;
        if (confirmMsg && !window.confirm(confirmMsg)) return;
        const originalLabel = btn.textContent;
        btn.disabled = true;
        btn.innerHTML = `<span class="spinner"></span>${escapeHtml(originalLabel)}`;
        try {
          const r = await fetch(btn.dataset.action, { method: "POST", credentials: "same-origin" });
          const data = await r.json().catch(() => ({}));
          if (!r.ok) {
            flash(data.detail || ("Request failed: " + r.status), true);
          } else {
            // Show server-supplied detail when available, otherwise the button label
            let msg = "OK · " + originalLabel.trim();
            if (typeof data.closed_trades === "number" || typeof data.expired_signals === "number") {
              msg = `OK · closed ${data.closed_trades || 0} duplicate trade(s), expired ${data.expired_signals || 0} signal(s)`;
            } else if (typeof data.fixed === "number" && typeof data.delta_realized === "number") {
              const sign = data.delta_realized >= 0 ? "+" : "";
              msg = `OK · fixed ${data.fixed} of ${data.total} closed trade(s); realized P/L delta ${sign}$${data.delta_realized.toFixed(2)}`;
            }
            flash(msg);
            refreshAfter(btn.dataset.action);
          }
        } catch (e) {
          flash(String(e), true);
        } finally {
          setTimeout(() => {
            btn.disabled = false;
            btn.textContent = originalLabel;
          }, 600);
        }
      });
    });
  };

  PMBot.bindSettingsForm = function (selector) {
    const form = document.querySelector(selector);
    if (!form) return;
    // Pre-fill from current bot settings
    fetch("/api/settings", { credentials: "same-origin" })
      .then((r) => r.ok ? r.json() : {})
      .then((data) => {
        Object.entries(data || {}).forEach(([k, v]) => {
          const inp = form.querySelector(`[name="${k}"]`);
          if (!inp) return;
          if (typeof v === "number" || typeof v === "string") { inp.value = v; inp.placeholder = String(v); }
        });
      })
      .catch(() => {});
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {};
      // Numeric inputs -> Number; selects / text inputs -> string.
      new FormData(form).forEach((v, k) => {
        if (v === "") return;
        const el = form.querySelector(`[name="${k}"]`);
        const isText = el && (el.tagName === "SELECT" || el.type === "text");
        payload[k] = isText ? v : Number(v);
      });
      const r = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify(payload),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) flash(data.detail || "Failed to save", true);
      else flash("Settings saved");
    });
  };

  // -------- renderers --------

  PMBot.renderStatus = function (data) {
    const paused = document.getElementById("stat-paused");
    if (paused) {
      paused.textContent = data.paused ? "PAUSED" : "RUNNING";
      paused.className = "badge " + (data.paused ? "amber" : "green");
    }
    const ks = document.getElementById("stat-killswitch");
    if (ks) {
      ks.textContent = data.kill_switch ? "ACTIVE" : "off";
      ks.className = "badge " + (data.kill_switch ? "red" : "green");
    }
    const nxt = document.getElementById("stat-next");
    if (nxt) nxt.textContent = data.next_cycle_at ? fmtDate(data.next_cycle_at) : "—";

    // Tab title indicator
    const baseTitle = document.title.replace(/^[●◯•]\s*/, "");
    if (data.kill_switch) document.title = "● " + baseTitle;
    else if (data.paused) document.title = "◯ " + baseTitle;
    else document.title = baseTitle;
  };

  PMBot.renderAccount = function (d) {
    const setVal = (id, value, fmtFn, isPnl) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = fmtFn ? fmtFn(value) : value;
      if (isPnl && typeof value === "number") {
        el.classList.remove("pos", "neg");
        const cls = pnlClass(value);
        if (cls) el.classList.add(cls);
      }
    };
    setVal("stat-balance", d.current_balance, (v) => "$" + fmt(v));
    setVal("stat-starting", d.starting_balance, (v) => "$" + fmt(v));
    setVal("stat-realized", d.realized_pnl, (v) => "$" + fmt(v), true);
    setVal("stat-unrealized", d.unrealized_pnl, (v) => "$" + fmt(v), true);
    setVal("stat-daily", d.daily_pnl, (v) => "$" + fmt(v), true);
    setVal("stat-dd", d.max_drawdown, fmtPct);
  };

  PMBot.renderMarkets = function (data) {
    const tbody = document.getElementById("tbl-markets");
    if (!tbody) return;
    if (!data.length) { tbody.innerHTML = emptyRow(6, "No scanned markets yet — click Run scan."); return; }
    tbody.innerHTML = data.slice(0, 10).map((m) =>
      `<tr><td><span class="badge">${m.source}</span></td>
       <td class="q" title="${escapeAttr(m.question)}">${escapeHtml(m.question)}</td>
       <td class="num">${fmt(m.yes_price, 3)}</td>
       <td class="num">${fmt(m.volume, 0)}</td>
       <td class="num">${fmt(m.spread, 3)}</td>
       <td class="num">${fmt(m.opportunity_score, 2)}</td></tr>`
    ).join("");
  };

  PMBot.renderMarketsFull = function (data) {
    const tbody = document.getElementById("tbl-markets-full");
    if (!tbody) return;
    setCount("markets-count", data.length);
    const newest = data.reduce((a, m) => (a && (a.fetched_at || "") >= (m.fetched_at || "") ? a : m), null);
    const updatedEl = document.getElementById("markets-updated");
    if (updatedEl) updatedEl.textContent = newest ? fmtDate(newest.fetched_at) : "—";
    if (!data.length) { tbody.innerHTML = emptyRow(9, "No markets yet — click Run scan."); return; }
    tbody.innerHTML = data.map((m) =>
      `<tr><td><span class="badge">${m.source}</span></td>
       <td class="q" title="${escapeAttr(m.question)}">${escapeHtml(m.question)}</td>
       <td class="num">${fmt(m.yes_price, 3)}</td><td class="num">${fmt(m.no_price, 3)}</td>
       <td class="num">${fmt(m.volume, 0)}</td><td class="num">${fmt(m.liquidity, 0)}</td>
       <td class="num">${fmt(m.spread, 3)}</td><td class="num">${fmt(m.opportunity_score, 2)}</td>
       <td>${fmtDate(m.expires_at)}</td></tr>`
    ).join("");
  };

  PMBot.renderPredictions = function (data) {
    const tbody = document.getElementById("tbl-predictions");
    if (!tbody) return;
    if (!data.length) { tbody.innerHTML = emptyRow(5, "No predictions yet."); return; }
    tbody.innerHTML = data.slice(0, 10).map((p) =>
      `<tr><td class="q" title="${escapeAttr(p.market_title)}">${escapeHtml(p.market_title)}</td>
       <td class="num">${fmt(p.estimated_probability, 3)}</td>
       <td class="num">${fmt(p.market_probability, 3)}</td>
       <td class="num">${fmt(p.confidence, 2)}</td>
       <td>${fmtDate(p.created_at)}</td></tr>`
    ).join("");
  };

  PMBot.renderPredictionsFull = function (data) {
    const tbody = document.getElementById("tbl-predictions-full");
    if (!tbody) return;
    if (!data.length) { tbody.innerHTML = emptyRow(10, "No predictions yet — they're created during the Predict step."); return; }
    tbody.innerHTML = data.map((p) =>
      `<tr><td class="q" title="${escapeAttr(p.market_title)}">${escapeHtml(p.market_title)}</td>
       <td><span class="badge">${p.platform}</span></td>
       <td class="num">${fmt(p.market_probability, 3)}</td>
       <td class="num">${fmt(p.estimated_probability, 3)}</td>
       <td class="num"><strong>${fmt(p.effective_probability, 3)}</strong></td>
       <td class="num">${fmtPct(p.trust_weight)}</td>
       <td class="num">${fmt(p.confidence, 2)}</td>
       <td>${escapeHtml(p.bull_case || "")}</td>
       <td>${escapeHtml(p.bear_case || "")}</td>
       <td>${fmtDate(p.created_at)}</td></tr>`
    ).join("");
  };

  PMBot.renderResearch = function (data) {
    const root = document.getElementById("research-list");
    if (!root) return;
    if (!data.length) { root.innerHTML = `<p class="muted">No research briefs yet.</p>`; return; }
    const q = (document.getElementById("research-q")?.value || "").toLowerCase();
    const filtered = q ? data.filter((r) => (r.market_title || "").toLowerCase().includes(q)) : data;
    root.innerHTML = filtered.map((r) => `
      <details class="research-card" ${q ? "open" : ""}>
        <summary><strong>${escapeHtml(r.market_title)}</strong> <span class="muted">· ${fmtDate(r.created_at)}</span></summary>
        <p>${escapeHtml(r.summary)}</p>
        <div class="narratives">
          <div><strong>Bull:</strong> ${escapeHtml(r.bull_narrative)}</div>
          <div><strong>Bear:</strong> ${escapeHtml(r.bear_narrative)}</div>
        </div>
      </details>
    `).join("");
  };

  PMBot.renderPositions = function (data, sel) {
    const tbody = document.querySelector(sel);
    if (!tbody) return;
    if (sel === "#tbl-open") data = data.filter((t) => t.status === "OPEN");
    setCount(sel === "#tbl-open" ? "open-count" : "closed-count", data.length);
    if (!data.length) {
      const cols = sel === "#tbl-open" ? 13 : 15;
      tbody.innerHTML = emptyRow(cols, sel === "#tbl-open" ? "No open positions." : "No closed positions yet.");
      return;
    }
    tbody.innerHTML = data.map((t) =>
      `<tr><td class="q" title="${escapeAttr(t.market_title)}">${escapeHtml(t.market_title)}</td>
       <td><span class="badge">${t.platform}</span></td>
       <td><span class="badge ${t.side === 'YES' ? 'green' : 'red'}">${t.side}</span></td>
       <td class="num">${fmt(t.entry_price, 3)}</td>
       <td class="num">${fmt(sel === "#tbl-closed" ? t.exit_price : t.current_price, 3)}</td>
       <td class="num">${fmt(t.estimated_probability, 3)}</td>
       <td class="num">${fmt(t.market_probability, 3)}</td>
       <td class="num">${fmt(t.edge, 3)}</td>
       <td class="num">${fmt(t.confidence, 2)}</td>
       <td class="num">${fmt(t.size, 2)}</td>
       <td class="num ${pnlClass(t.unrealized_pnl)}">${fmt(t.unrealized_pnl, 2)}</td>
       <td class="num ${pnlClass(t.realized_pnl)}">${fmt(t.realized_pnl, 2)}</td>
       <td>${statusBadge(t.status)}</td>
       <td>${fmtDate(t.opened_at)}</td>
       <td>${fmtDate(t.closed_at)}</td></tr>`
    ).join("");
  };

  function statusBadge(status) {
    // Unified across pages: amber = in-progress, green = resolved-positive,
    // muted = resolved-neutral, red = halted.
    const map = {
      ACTIVE: "amber",
      OPEN: "amber",
      PROMOTED: "green",
      CLOSED: "muted",
      EXPIRED: "muted",
    };
    const cls = map[status] || "muted";
    return `<span class="badge ${cls}">${status}</span>`;
  }

  PMBot.renderWatchlistActive = function (data) {
    const tbody = document.getElementById("tbl-watchlist-active");
    if (!tbody) return;
    if (!data.length) { tbody.innerHTML = emptyRow(13, "No active watchlist signals."); }
    else {
      tbody.innerHTML = data.map((s) =>
        `<tr><td>${statusBadge(s.status)}</td>
         <td class="q" title="${escapeAttr(s.market_title)}">${escapeHtml(s.market_title)}</td>
         <td><span class="badge">${s.platform}</span></td>
         <td><span class="badge ${s.side === 'YES' ? 'green' : 'red'}">${s.side}</span></td>
         <td class="num">${fmt(s.market_probability, 3)}</td>
         <td class="num">${fmt(s.estimated_probability, 3)}</td>
         <td class="num">${fmt(s.edge, 3)}</td>
         <td class="num">${fmt(s.confidence, 2)}</td>
         <td>${escapeHtml(s.bullish_summary || "")}</td>
         <td>${escapeHtml(s.bearish_summary || "")}</td>
         <td class="muted">${escapeHtml(s.skip_reason || "")}</td>
         <td>${fmtDate(s.created_at)}</td>
         <td>${fmtDate(s.expires_at)}</td></tr>`
      ).join("");
    }
    // Stat cards
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setText("w-active", data.length);
    const topEdge = data[0] ? fmt(data[0].edge, 3) : "—";
    setText("w-top-edge", topEdge);
  };

  PMBot.renderWatchlistAll = function (data) {
    const tbody = document.getElementById("tbl-watchlist-all");
    if (!tbody) return;
    if (!data.length) { tbody.innerHTML = emptyRow(9, "No watchlist signals yet."); return; }
    tbody.innerHTML = data.slice(0, 100).map((s) =>
      `<tr><td>${statusBadge(s.status)}</td>
       <td class="q" title="${escapeAttr(s.market_title)}">${escapeHtml(s.market_title)}</td>
       <td><span class="badge">${s.platform}</span></td>
       <td><span class="badge ${s.side === 'YES' ? 'green' : 'red'}">${s.side}</span></td>
       <td class="num">${fmt(s.edge, 3)}</td>
       <td class="num">${fmt(s.confidence, 2)}</td>
       <td>${s.promoted_to_trade ? `<a href="/positions">trade #${s.paper_trade_id}</a>` : "—"}</td>
       <td>${fmtDate(s.created_at)}</td>
       <td>${fmtDate(s.expires_at)}</td></tr>`
    ).join("");
    // Counts
    const promoted = data.filter((s) => s.promoted_to_trade).length;
    const expired = data.filter((s) => s.status === "EXPIRED").length;
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setText("w-promoted", promoted);
    setText("w-expired", expired);
  };

  PMBot.renderMetrics = function (d) {
    const set = (id, value) => { const el = document.getElementById(id); if (el) el.textContent = value; };
    set("m-win", fmtPct(d.win_rate));
    set("m-brier", fmt(d.brier_score, 4));
    set("m-pf", d.profit_factor === null ? "—" : fmt(d.profit_factor, 2));
    set("m-sharpe", fmt(d.sharpe, 2));
    set("m-n", d.n_closed);

    const tbody = document.getElementById("tbl-calibration");
    if (tbody) {
      tbody.innerHTML = (d.calibration || []).map((c) =>
        `<tr><td class="num">${c.bin}</td><td class="num">${fmt(c.predicted, 2)}</td>
         <td class="num">${c.actual === null ? "—" : fmt(c.actual, 2)}</td>
         <td class="num">${c.n}</td></tr>`
      ).join("");
    }
    drawPnlChart(d.cumulative_pnl || []);
  };

  function formatUsdShort(v) {
    const sign = v < 0 ? "-" : "";
    const a = Math.abs(v);
    if (a >= 1e6) return `${sign}$${(a / 1e6).toFixed(2)}M`;
    if (a >= 1e3) return `${sign}$${(a / 1e3).toFixed(1)}k`;
    if (a >= 100) return `${sign}$${a.toFixed(0)}`;
    return `${sign}$${a.toFixed(2)}`;
  }

  function formatTickTime(iso) {
    try {
      const d = new Date(iso);
      // Same-day labels show time; older labels include date.
      const now = new Date();
      const sameDay = d.toDateString() === now.toDateString();
      return sameDay
        ? d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
        : d.toLocaleDateString([], { month: "short", day: "numeric" });
    } catch (_) { return iso; }
  }

  function buildGradient(ctx, area, positive) {
    const g = ctx.createLinearGradient(0, area.top, 0, area.bottom);
    if (positive) {
      g.addColorStop(0, "rgba(34, 211, 238, 0.28)");
      g.addColorStop(1, "rgba(34, 211, 238, 0)");
    } else {
      g.addColorStop(0, "rgba(239, 68, 68, 0.20)");
      g.addColorStop(1, "rgba(239, 68, 68, 0)");
    }
    return g;
  }

  function drawPnlChart(series) {
    const canvas = document.getElementById("pnl-chart");
    if (!canvas || !window.Chart) return;
    const labels = series.map((s) => s.t);
    const data = series.map((s) => s.pnl);
    const last = data.length ? data[data.length - 1] : 0;
    const lineColor = last < 0 ? "#ef4444" : "#22d3ee";

    if (pnlChart && pnlChart.canvas !== canvas) {
      try { pnlChart.destroy(); } catch (_) {}
      pnlChart = null;
    }
    if (pnlChart) {
      pnlChart.data.labels = labels;
      pnlChart.data.datasets[0].data = data;
      pnlChart.data.datasets[0].borderColor = lineColor;
      pnlChart.update("none");
      return;
    }

    pnlChart = new Chart(canvas, {
      type: "line",
      data: {
        labels,
        datasets: [{
          label: "Cumulative P/L",
          data,
          borderColor: lineColor,
          borderWidth: 2,
          tension: 0.25,
          fill: true,
          pointRadius: 0,
          pointHoverRadius: 5,
          pointHoverBackgroundColor: lineColor,
          pointHoverBorderColor: "#05070d",
          pointHoverBorderWidth: 2,
          backgroundColor: (ctx) => {
            const { chart } = ctx;
            const { chartArea } = chart;
            if (!chartArea) return null;
            return buildGradient(chart.ctx, chartArea, last >= 0);
          },
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: {
            ticks: {
              color: "#94a3b8",
              maxTicksLimit: 6,
              maxRotation: 0,
              autoSkipPadding: 16,
              callback: function (value) { return formatTickTime(this.getLabelForValue(value)); },
            },
            grid: { color: "rgba(148, 163, 184, 0.08)", drawTicks: false },
            border: { color: "rgba(148, 163, 184, 0.2)" },
          },
          y: {
            ticks: {
              color: "#94a3b8",
              callback: (v) => formatUsdShort(v),
            },
            grid: { color: "rgba(148, 163, 184, 0.08)", drawTicks: false },
            border: { display: false },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(11, 18, 32, 0.96)",
            borderColor: "rgba(34, 211, 238, 0.6)",
            borderWidth: 1,
            titleColor: "#e5e7eb",
            bodyColor: "#e5e7eb",
            padding: 10,
            displayColors: false,
            callbacks: {
              title: (items) => {
                if (!items.length) return "";
                try { return new Date(items[0].label).toLocaleString(); }
                catch (_) { return items[0].label; }
              },
              label: (ctx) => {
                const v = ctx.parsed.y;
                const sign = v > 0 ? "+" : "";
                return `P/L: ${sign}$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
              },
            },
          },
        },
      },
    });
  }

  // -------- quant equities --------
  const _charts = {};
  function lineChart(canvasId, labels, datasets, opts) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !window.Chart) return;
    if (_charts[canvasId]) {
      _charts[canvasId].data.labels = labels;
      _charts[canvasId].data.datasets.forEach((ds, k) => { ds.data = datasets[k] ? datasets[k].data : []; });
      _charts[canvasId].update("none");
      return;
    }
    _charts[canvasId] = new Chart(canvas, {
      type: "line",
      data: { labels, datasets: datasets.map((d) => ({
        label: d.label, data: d.data, borderColor: d.color, borderWidth: 2,
        tension: 0.2, pointRadius: 0, pointHoverRadius: 4, fill: false,
      })) },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { ticks: { color: "#5d6e8e", maxTicksLimit: 7, maxRotation: 0 }, grid: { color: "rgba(148,163,184,0.06)" } },
          y: { ticks: { color: "#5d6e8e", callback: (v) => (opts && opts.pct ? (v).toFixed(2) + "x" : v) }, grid: { color: "rgba(148,163,184,0.06)" } },
        },
        plugins: { legend: { display: datasets.length > 1, labels: { color: "#9fb1d0", boxWidth: 12 } },
          tooltip: { backgroundColor: "rgba(12,19,34,0.96)", borderColor: "rgba(34,211,238,0.5)", borderWidth: 1 } },
      },
    });
  }

  PMBot.renderQuantAccount = function (d) {
    if (!d || d.equity === undefined) return;
    const set = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
    const setp = (id, v, fn) => { const e = document.getElementById(id); if (!e) return; e.textContent = fn(v); e.classList.remove("pos","neg"); if (typeof v==="number" && v) e.classList.add(v>0?"pos":"neg"); };
    set("q-equity", "$" + fmt(d.equity));
    setp("q-return", d.total_return, (v) => fmtPct(v));
    set("q-lev", (d.leverage !== undefined ? fmt(d.leverage, 2) + "×" : "—"));
    set("q-cash", "$" + fmt(d.cash));
    set("q-invested", "$" + fmt(d.invested));
    setp("q-unreal", d.unrealized_pnl, (v) => "$" + fmt(v));
    setp("q-real", d.realized_pnl, (v) => "$" + fmt(v));
    set("q-dd", fmtPct(d.max_drawdown));
    set("q-rebal", d.last_rebalance_at ? fmtDate(d.last_rebalance_at) : "not yet");
  };

  PMBot.renderQuantEquity = function (arr) {
    if (!arr || !arr.length) return;
    const labels = arr.map((s) => fmtDate(s.t));
    lineChart("quant-eq-chart", labels, [{ label: "Paper equity", data: arr.map((s) => s.equity), color: "#22d3ee" }]);
  };

  PMBot.renderQuantBacktest = function (d) {
    if (!d || d.cagr === undefined) return;
    const set = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
    set("bt-cagr", fmtPct(d.cagr));
    set("bt-sharpe", fmt(d.sharpe, 2));
    set("bt-dd", fmtPct(d.max_drawdown));
    set("bt-calmar", fmt(d.calmar, 2));
    set("bt-oos", fmtPct(d.oos_cagr));
    set("bt-bench", `${fmtPct(d.bench_cagr)} / ${fmtPct(d.bench_max_drawdown)}`);
    const curve = d.curve || [];
    if (curve.length) {
      const labels = curve.map((p) => { try { return new Date(p.t*1000).toLocaleDateString(); } catch(_) { return ""; } });
      lineChart("bt-chart", labels, [
        { label: "Strategy", data: curve.map((p) => p.eq), color: "#22d3ee" },
        { label: "SPY buy & hold", data: curve.map((p) => p.bench), color: "#9fb1d0" },
      ], { pct: true });
    }
  };

  PMBot.renderQuantPositions = function (rows) {
    const tbody = document.getElementById("tbl-quant-positions");
    if (!tbody) return;
    setCount("q-pos-count", rows.length);
    if (!rows.length) { tbody.innerHTML = emptyRow(7, "No holdings yet — runs on the first rebalance."); return; }
    tbody.innerHTML = rows.map((p) =>
      `<tr><td><span class="badge">${escapeHtml(p.ticker)}</span></td>
       <td class="num">${fmt(p.shares, 2)}</td>
       <td class="num">${fmt(p.avg_price, 2)}</td>
       <td class="num">${fmt(p.current_price, 2)}</td>
       <td class="num">$${fmt(p.market_value, 0)}</td>
       <td class="num">${fmtPct(p.target_weight)}</td>
       <td class="num ${pnlClass(p.unrealized_pnl)}">${fmt(p.unrealized_pnl, 2)}</td></tr>`
    ).join("");
  };

  PMBot.renderQuantSignals = function (rows) {
    const tbody = document.getElementById("tbl-quant-signals");
    if (!tbody) return;
    if (!rows.length) { tbody.innerHTML = emptyRow(8, "No signals yet — runs on the first rebalance."); return; }
    tbody.innerHTML = rows.map((s) =>
      `<tr><td><span class="badge ${s.selected ? 'green' : ''}">${escapeHtml(s.ticker)}</span></td>
       <td class="num ${pnlClass(s.momentum_score)}">${fmtPct(s.momentum_score)}</td>
       <td class="num">${fmtPct(s.abs_momentum)}</td>
       <td class="num">${fmtPct(s.vol_annual)}</td>
       <td>${s.above_sma ? '<span class="badge green">yes</span>' : '<span class="badge muted">no</span>'}</td>
       <td>${s.eligible ? '<span class="badge green">yes</span>' : '<span class="badge muted">no</span>'}</td>
       <td>${s.selected ? '<span class="badge green">held</span>' : '<span class="badge muted">—</span>'}</td>
       <td class="num">${s.weight > 0 ? fmtPct(s.weight) : '—'}</td></tr>`
    ).join("");
  };

  PMBot.renderQuantTrades = function (rows) {
    const tbody = document.getElementById("tbl-quant-trades");
    if (!tbody) return;
    if (!rows.length) { tbody.innerHTML = emptyRow(8, "No trades yet."); return; }
    tbody.innerHTML = rows.map((t) =>
      `<tr><td>${fmtDate(t.created_at)}</td>
       <td><span class="badge">${escapeHtml(t.ticker)}</span></td>
       <td><span class="badge ${t.side === 'BUY' ? 'green' : 'red'}">${t.side}</span></td>
       <td class="num">${fmt(t.shares, 2)}</td>
       <td class="num">${fmt(t.price, 2)}</td>
       <td class="num">$${fmt(t.value, 0)}</td>
       <td class="num">${fmt(t.cost, 2)}</td>
       <td class="muted">${escapeHtml(t.reason)}</td></tr>`
    ).join("");
  };

  // -------- crypto funding carry --------
  PMBot.renderCryptoAccount = function (d) {
    if (!d || d.equity === undefined) return;
    const set = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
    const setp = (id, v, fn) => { const e = document.getElementById(id); if (!e) return; e.textContent = fn(v); e.classList.remove("pos","neg"); if (typeof v==="number" && v) e.classList.add(v>0?"pos":"neg"); };
    set("c-equity", "$" + fmt(d.equity));
    setp("c-return", d.total_return, (v) => fmtPct(v));
    setp("c-funding", d.realized_pnl, (v) => "$" + fmt(v, 2));
    set("c-fees", "$" + fmt(d.fees_paid, 2));
    set("c-rebal", d.last_rebalance_at ? fmtDate(d.last_rebalance_at) : "not yet");
  };

  PMBot.renderCryptoBacktest = function (d) {
    if (!d || d.apr === undefined) return;
    const set = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
    set("cb-apr", fmtPct(d.apr));
    set("cb-sharpe", fmt(d.sharpe, 2));
    set("cb-vol", fmtPct(d.vol));
    set("cb-dd", fmtPct(d.max_drawdown));
    set("cb-pos", fmtPct(d.pct_periods_positive));
    const curve = d.curve || [];
    if (curve.length) {
      const labels = curve.map((p) => { try { return new Date(p.t).toLocaleDateString(); } catch(_) { return ""; } });
      lineChart("crypto-bt-chart", labels, [{ label: "Carry equity", data: curve.map((p) => p.eq), color: "#34d399" }], { pct: true });
    }
  };

  PMBot.renderCryptoFunding = function (rows) {
    const tbody = document.getElementById("tbl-crypto-funding");
    if (!tbody) return;
    if (!rows.length) { tbody.innerHTML = emptyRow(5, "No funding data yet — runs every 4h."); return; }
    tbody.innerHTML = rows.map((r) =>
      `<tr><td><span class="badge ${r.selected ? 'green' : ''}">${escapeHtml(r.coin)}</span></td>
       <td class="num ${pnlClass(r.funding_rate)}">${fmt(r.funding_rate * 100, 4)}%</td>
       <td class="num ${pnlClass(r.funding_apr)}"><strong>${fmtPct(r.funding_apr)}</strong></td>
       <td class="num">${r.mark_price ? fmt(r.mark_price, 2) : '—'}</td>
       <td>${r.selected ? '<span class="badge green">yes</span>' : '<span class="badge muted">—</span>'}</td></tr>`
    ).join("");
  };

  PMBot.renderCryptoEquity = function (arr) {
    if (!arr || !arr.length) return;
    lineChart("crypto-eq-chart", arr.map((s) => fmtDate(s.t)), [{ label: "Paper equity", data: arr.map((s) => s.equity), color: "#34d399" }]);
  };

  PMBot.renderCryptoPositions = function (rows) {
    const tbody = document.getElementById("tbl-crypto-positions");
    if (!tbody) return;
    const np = document.getElementById("c-npos"); if (np) np.textContent = rows.length;
    if (!rows.length) { tbody.innerHTML = emptyRow(7, "No open positions — opens when a coin's funding clears the hurdle."); return; }
    tbody.innerHTML = rows.map((p) =>
      `<tr><td><span class="badge">${escapeHtml(p.coin)}</span></td>
       <td class="num">$${fmt(p.notional, 0)}</td>
       <td class="num">${fmtPct(p.entry_funding_apr)}</td>
       <td class="num ${pnlClass(p.current_funding_apr)}">${fmtPct(p.current_funding_apr)}</td>
       <td class="num pos">$${fmt(p.accrued_funding, 2)}</td>
       <td class="num">$${fmt(p.fees, 2)}</td>
       <td>${fmtDate(p.opened_at)}</td></tr>`
    ).join("");
  };

  PMBot.renderCryptoTrades = function (rows) {
    const tbody = document.getElementById("tbl-crypto-trades");
    if (!tbody) return;
    if (!rows.length) { tbody.innerHTML = emptyRow(6, "No trades yet."); return; }
    tbody.innerHTML = rows.map((t) =>
      `<tr><td>${fmtDate(t.created_at)}</td>
       <td><span class="badge">${escapeHtml(t.coin)}</span></td>
       <td><span class="badge ${t.action === 'OPEN' ? 'green' : 'muted'}">${t.action}</span></td>
       <td class="num">$${fmt(t.notional, 0)}</td>
       <td class="num">${fmtPct(t.funding_apr)}</td>
       <td class="num">$${fmt(t.fee, 2)}</td></tr>`
    ).join("");
  };

  PMBot.renderDivergences = function (rows) {
    const tbody = document.getElementById("tbl-divergences");
    if (!tbody) return;
    if (!rows.length) {
      tbody.innerHTML = emptyRow(8, "No cross-platform divergences right now — needs the same event live on both Kalshi and Polymarket.");
      return;
    }
    tbody.innerHTML = rows.map((d) =>
      `<tr><td class="num"><strong>${fmt(d.gap, 3)}</strong></td>
       <td class="num">${fmtPct(d.similarity)}</td>
       <td><span class="badge green">${d.cheaper_source}</span></td>
       <td class="q" title="${escapeAttr(d.question_a)}">${escapeHtml(d.question_a)}</td>
       <td class="num">${fmt(d.yes_price_a, 3)}</td>
       <td class="q" title="${escapeAttr(d.question_b)}">${escapeHtml(d.question_b)}</td>
       <td class="num">${fmt(d.yes_price_b, 3)}</td>
       <td>${fmtDate(d.detected_at)}</td></tr>`
    ).join("");
  };

  // -------- v1.5 renderers --------

  PMBot.renderCalibrationByCategory = function (data) {
    const overall = data.overall || {};
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setText("m-resolved-n", overall.n || 0);
    setText("m-resolved-acc", fmtPct(overall.accuracy || 0));
    setText("m-resolved-brier", fmt(overall.brier || 0, 4));
    const tbody = document.getElementById("tbl-cal-by-cat");
    if (!tbody) return;
    const rows = data.by_category || [];
    if (!rows.length) { tbody.innerHTML = emptyRow(5, "No resolved predictions yet."); return; }
    tbody.innerHTML = rows.map((c) =>
      `<tr><td>${escapeHtml(c.category)}</td>
       <td class="num">${c.n}</td>
       <td class="num">${fmtPct(c.accuracy)}</td>
       <td class="num">${fmt(c.brier, 4)}</td>
       <td class="num ${pnlClass(c.avg_realized_edge)}">${fmt(c.avg_realized_edge, 3)}</td></tr>`
    ).join("");
  };

  PMBot.renderSources = function (rows) {
    const tbody = document.getElementById("tbl-sources");
    if (!tbody) return;
    if (!rows.length) { tbody.innerHTML = emptyRow(11, "No source performance data yet — sources are evaluated once predictions resolve."); return; }
    tbody.innerHTML = rows.map((r) =>
      `<tr><td class="q" title="${escapeAttr(r.name)}">${r.url ? `<a href="${escapeAttr(r.url)}" target="_blank" rel="noopener">${escapeHtml(r.name)}</a>` : escapeHtml(r.name)}</td>
       <td><span class="badge">${escapeHtml(r.source_type || "")}</span></td>
       <td><span class="badge">${escapeHtml(r.category || "")}</span></td>
       <td class="num">${r.total_mentions}</td>
       <td class="num">${r.linked_predictions}</td>
       <td class="num">${r.resolved_predictions}</td>
       <td class="num">${r.correct_predictions}</td>
       <td class="num">${fmtPct(r.accuracy)}</td>
       <td class="num">${fmt(r.avg_brier, 4)}</td>
       <td class="num ${pnlClass(r.avg_edge)}">${fmt(r.avg_edge, 3)}</td>
       <td class="num ${pnlClass(r.profitability_proxy)}">${fmt(r.profitability_proxy, 3)}</td></tr>`
    ).join("");
  };

  PMBot.renderLLMUsage = function (d) {
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setText("llm-cost-today",  "$" + fmt(d.cost_today || 0, 4));
    setText("llm-cost-week",   "$" + fmt(d.cost_week || 0, 4));
    setText("llm-cost-month",  "$" + fmt(d.cost_month || 0, 4));
    setText("llm-tokens-today", (d.tokens_today || 0).toLocaleString());
    setText("llm-calls-today",  d.calls_today || 0);
    setText("llm-failed-today", d.failed_calls_today || 0);
    const pct = d.budget_used_pct || 0;
    const pctEl = document.getElementById("llm-budget-pct");
    if (pctEl) {
      pctEl.textContent = fmtPct(pct);
      pctEl.classList.remove("pos", "neg");
      if (pct >= 1.0) pctEl.classList.add("neg");
      else if (pct >= 0.8) pctEl.classList.add("neg"); // visual warning at 80%
    }

    const tbodyOp = document.getElementById("tbl-llm-by-op");
    if (tbodyOp) {
      const rows = d.by_operation || [];
      tbodyOp.innerHTML = rows.length
        ? rows.map((r) => `<tr><td>${escapeHtml(r.operation)}</td><td class="num">${r.calls}</td><td class="num">$${fmt(r.cost, 4)}</td></tr>`).join("")
        : emptyRow(3, "No LLM calls in the last 7 days.");
    }
    const tbodyM = document.getElementById("tbl-llm-by-model");
    if (tbodyM) {
      const rows = d.by_model || [];
      tbodyM.innerHTML = rows.length
        ? rows.map((r) => `<tr><td>${escapeHtml(r.model)}</td><td class="num">${r.calls}</td><td class="num">$${fmt(r.cost, 4)}</td></tr>`).join("")
        : emptyRow(3, "No LLM calls in the last 7 days.");
    }
    const tbodyR = document.getElementById("tbl-llm-recent");
    if (tbodyR) {
      const rows = d.recent || [];
      tbodyR.innerHTML = rows.length
        ? rows.map((r) =>
          `<tr><td>${fmtDate(r.created_at)}</td>
           <td class="muted">${escapeHtml(r.model || "")}</td>
           <td>${escapeHtml(r.operation || "")}</td>
           <td class="num">${(r.input_tokens || 0).toLocaleString()}</td>
           <td class="num">${(r.output_tokens || 0).toLocaleString()}</td>
           <td class="num">$${fmt(r.estimated_cost || 0, 5)}</td>
           <td>${r.success ? `<span class="badge green">OK</span>` : `<span class="badge red">FAIL</span>`}</td>
           <td class="muted">${escapeHtml(r.error_message || "")}</td></tr>`
        ).join("")
        : emptyRow(8, "No recent LLM calls.");
    }
  };

  PMBot.renderDrift = function (d) {
    const tbodyCp = document.getElementById("tbl-drift-cp");
    if (tbodyCp) {
      const rows = d.by_checkpoint || [];
      tbodyCp.innerHTML = rows.length
        ? rows.map((r) =>
          `<tr><td><span class="badge">${escapeHtml(r.checkpoint)}</span></td>
           <td class="num">${r.n}</td>
           <td class="num ${pnlClass(r.avg_signed_drift)}">${fmt(r.avg_signed_drift, 4)}</td>
           <td class="num">${fmtPct(r.pct_positive)}</td></tr>`
        ).join("")
        : emptyRow(4, "No drift data yet — predictions need to age 1h+ before the first checkpoint.");
    }
    const tbodyR = document.getElementById("tbl-drift-recent");
    if (tbodyR) {
      const rows = (d.recent || []).slice(0, 50);
      // Sort by |signed drift| desc
      rows.sort((a, b) => Math.abs(b.drift_signed) - Math.abs(a.drift_signed));
      tbodyR.innerHTML = rows.length
        ? rows.map((r) =>
          `<tr><td class="q" title="${escapeAttr(r.market_title)}">${escapeHtml(r.market_title)}</td>
           <td><span class="badge">${escapeHtml(r.category || "")}</span></td>
           <td><span class="badge">${escapeHtml(r.checkpoint_label)}</span></td>
           <td class="num">${fmt(r.initial_market_probability, 3)}</td>
           <td class="num">${fmt(r.current_market_probability, 3)}</td>
           <td class="num ${pnlClass(r.drift_signed)}">${fmt(r.drift_signed, 4)}</td>
           <td class="num">${fmt(r.hours_since_prediction, 1)}</td>
           <td>${fmtDate(r.captured_at)}</td></tr>`
        ).join("")
        : emptyRow(8, "No drift snapshots yet.");
    }
  };

  PMBot.startOverviewPolling = function () {
    PMBot.pollEndpoint("/api/status", PMBot.renderStatus, 5000);
    PMBot.pollEndpoint("/api/account", PMBot.renderAccount, 5000);
    PMBot.pollEndpoint("/api/markets", PMBot.renderMarkets, 5000);
    PMBot.pollEndpoint("/api/predictions", PMBot.renderPredictions, 5000);
    PMBot.pollEndpoint("/api/positions?status=open", (d) => PMBot.renderPositions(d, "#tbl-open"), 5000);
    PMBot.pollEndpoint("/api/metrics", (d) => drawPnlChart(d.cumulative_pnl || []), 10000);
  };

  function escapeHtml(s) {
    if (!s) return "";
    return String(s)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }
  function escapeAttr(s) { return escapeHtml(s); }

  document.addEventListener("DOMContentLoaded", startLivePill);

  window.PMBot = PMBot;
})();
