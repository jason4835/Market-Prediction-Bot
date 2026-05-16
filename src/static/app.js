// Lightweight dashboard helpers. Exposed under window.PMBot.
(function () {
  const PMBot = {};
  let pnlChart = null;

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
    try { return new Date(s).toLocaleString(); } catch (_) { return s; }
  }

  function flash(msg, isError) {
    const el = document.getElementById("flash");
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle("error", !!isError);
    el.hidden = false;
    setTimeout(() => { el.hidden = true; }, 4000);
  }

  PMBot.fmt = fmt;
  PMBot.fmtPct = fmtPct;

  PMBot.pollEndpoint = function (url, renderer, intervalMs) {
    async function tick() {
      try {
        const r = await fetch(url, { credentials: "same-origin" });
        if (!r.ok) throw new Error("HTTP " + r.status);
        const data = await r.json();
        renderer(data);
      } catch (e) {
        console.warn("poll", url, e);
      }
    }
    tick();
    setInterval(tick, intervalMs);
  };

  PMBot.bindControls = function () {
    document.querySelectorAll("[data-action]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        try {
          const r = await fetch(btn.dataset.action, { method: "POST", credentials: "same-origin" });
          const data = await r.json().catch(() => ({}));
          if (!r.ok) {
            flash(data.detail || ("Request failed: " + r.status), true);
          } else {
            flash("OK: " + btn.textContent.trim());
          }
        } catch (e) {
          flash(String(e), true);
        } finally {
          setTimeout(() => { btn.disabled = false; }, 800);
        }
      });
    });
  };

  PMBot.bindSettingsForm = function (selector) {
    const form = document.querySelector(selector);
    if (!form) return;
    fetch("/api/status", { credentials: "same-origin" }).catch(() => {});
    // Pre-fill from a settings GET would require a route; skip — admin fills empty fields then submits.
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {};
      new FormData(form).forEach((v, k) => { if (v !== "") payload[k] = Number(v); });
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
  };

  PMBot.renderAccount = function (d) {
    const set = (id, value, fmtFn) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = fmtFn ? fmtFn(value) : value;
      if (typeof value === "number") {
        el.classList.remove("pos", "neg");
        el.classList.add(pnlClass(value));
      }
    };
    set("stat-balance", d.current_balance, (v) => "$" + fmt(v));
    set("stat-starting", d.starting_balance, (v) => "$" + fmt(v));
    set("stat-realized", d.realized_pnl, (v) => "$" + fmt(v));
    set("stat-unrealized", d.unrealized_pnl, (v) => "$" + fmt(v));
    set("stat-daily", d.daily_pnl, (v) => "$" + fmt(v));
    set("stat-dd", d.max_drawdown, fmtPct);
  };

  PMBot.renderMarkets = function (data) {
    const tbody = document.getElementById("tbl-markets");
    if (!tbody) return;
    tbody.innerHTML = data.slice(0, 10).map((m) =>
      `<tr><td><span class="badge">${m.source}</span></td><td>${escapeHtml(m.question)}</td>
       <td>${fmt(m.yes_price, 3)}</td><td>${fmt(m.volume, 0)}</td>
       <td>${fmt(m.spread, 3)}</td><td>${fmt(m.opportunity_score, 2)}</td></tr>`
    ).join("");
  };

  PMBot.renderMarketsFull = function (data) {
    const tbody = document.getElementById("tbl-markets-full");
    if (!tbody) return;
    tbody.innerHTML = data.map((m) =>
      `<tr><td><span class="badge">${m.source}</span></td><td>${escapeHtml(m.question)}</td>
       <td>${fmt(m.yes_price, 3)}</td><td>${fmt(m.no_price, 3)}</td>
       <td>${fmt(m.volume, 0)}</td><td>${fmt(m.liquidity, 0)}</td>
       <td>${fmt(m.spread, 3)}</td><td>${fmt(m.opportunity_score, 2)}</td>
       <td>${fmtDate(m.expires_at)}</td></tr>`
    ).join("");
  };

  PMBot.renderPredictions = function (data) {
    const tbody = document.getElementById("tbl-predictions");
    if (!tbody) return;
    tbody.innerHTML = data.slice(0, 10).map((p) =>
      `<tr><td>${escapeHtml(p.market_title)}</td>
       <td>${fmt(p.estimated_probability, 3)}</td>
       <td>${fmt(p.market_probability, 3)}</td>
       <td>${fmt(p.confidence, 2)}</td>
       <td>${fmtDate(p.created_at)}</td></tr>`
    ).join("");
  };

  PMBot.renderPredictionsFull = function (data) {
    const tbody = document.getElementById("tbl-predictions-full");
    if (!tbody) return;
    tbody.innerHTML = data.map((p) =>
      `<tr><td>${escapeHtml(p.market_title)}</td>
       <td><span class="badge">${p.platform}</span></td>
       <td>${fmt(p.estimated_probability, 3)}</td>
       <td>${fmt(p.market_probability, 3)}</td>
       <td>${fmt(p.confidence, 2)}</td>
       <td>${escapeHtml(p.bull_case || "")}</td>
       <td>${escapeHtml(p.bear_case || "")}</td>
       <td>${fmtDate(p.created_at)}</td></tr>`
    ).join("");
  };

  PMBot.renderResearch = function (data) {
    const root = document.getElementById("research-list");
    if (!root) return;
    root.innerHTML = data.map((r) => `
      <div class="research-card">
        <h3>${escapeHtml(r.market_title)}</h3>
        <div class="muted">${fmtDate(r.created_at)}</div>
        <p>${escapeHtml(r.summary)}</p>
        <div class="narratives">
          <div><strong>Bull:</strong> ${escapeHtml(r.bull_narrative)}</div>
          <div><strong>Bear:</strong> ${escapeHtml(r.bear_narrative)}</div>
        </div>
      </div>
    `).join("");
  };

  PMBot.renderPositions = function (data, sel) {
    const tbody = document.querySelector(sel);
    if (!tbody) return;
    if (sel === "#tbl-open") data = data.filter((t) => t.status === "OPEN");
    tbody.innerHTML = data.map((t) =>
      `<tr><td>${escapeHtml(t.market_title)}</td>
       <td><span class="badge">${t.platform}</span></td>
       <td><span class="badge ${t.side === 'YES' ? 'green' : 'red'}">${t.side}</span></td>
       <td>${fmt(t.entry_price, 3)}</td>
       <td>${fmt(sel === "#tbl-closed" ? t.exit_price : t.current_price, 3)}</td>
       <td>${fmt(t.estimated_probability, 3)}</td>
       <td>${fmt(t.market_probability, 3)}</td>
       <td>${fmt(t.edge, 3)}</td>
       <td>${fmt(t.confidence, 2)}</td>
       <td>${fmt(t.size, 2)}</td>
       <td class="${pnlClass(t.unrealized_pnl)}">${fmt(t.unrealized_pnl, 2)}</td>
       <td class="${pnlClass(t.realized_pnl)}">${fmt(t.realized_pnl, 2)}</td>
       <td><span class="badge ${t.status === 'OPEN' ? 'amber' : ''}">${t.status}</span></td>
       <td>${fmtDate(t.opened_at)}</td>
       <td>${fmtDate(t.closed_at)}</td></tr>`
    ).join("");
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
        `<tr><td>${c.bin}</td><td>${fmt(c.predicted, 2)}</td>
         <td>${c.actual === null ? "—" : fmt(c.actual, 2)}</td>
         <td>${c.n}</td></tr>`
      ).join("");
    }
    drawPnlChart(d.cumulative_pnl || []);
  };

  function drawPnlChart(series) {
    const canvas = document.getElementById("pnl-chart");
    if (!canvas || !window.Chart) return;
    const labels = series.map((s) => s.t);
    const data = series.map((s) => s.pnl);
    if (pnlChart) { pnlChart.data.labels = labels; pnlChart.data.datasets[0].data = data; pnlChart.update(); return; }
    pnlChart = new Chart(canvas, {
      type: "line",
      data: { labels, datasets: [{ label: "Cumulative P/L", data, borderColor: "#22d3ee", tension: 0.2, fill: false }] },
      options: {
        scales: { x: { ticks: { color: "#94a3b8" } }, y: { ticks: { color: "#94a3b8" } } },
        plugins: { legend: { labels: { color: "#e5e7eb" } } },
      },
    });
  }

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

  window.PMBot = PMBot;
})();
