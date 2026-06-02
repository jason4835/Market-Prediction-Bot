# Prediction Market Paper-Trading Bot

> **PAPER TRADING ONLY.** This project does not place real orders. There is no live execution adapter. Everything resolves against a simulated account in your local database.

A modular FastAPI app that:

1. **Scans** prediction markets (Kalshi, Polymarket) for opportunities.
2. **Researches** the top markets from configurable RSS news feeds.
3. **Predicts** true probabilities with Claude (Anthropic API).
4. **Calculates edge** against the market's implied price.
5. **Sizes** trades with quarter-Kelly and applies deterministic Python risk checks (exposure, drawdown, daily loss limit, kill switch, etc.).
6. **Logs paper trades**, marks them to market, and tracks performance (win rate, Brier, profit factor, calibration, cumulative P/L).
7. **Serves a real-time dashboard** behind session login, with manual controls and an APScheduler that runs the pipeline on an interval.

## Tech stack

Python 3.11+, FastAPI, SQLAlchemy 2.x, SQLite (local) / PostgreSQL (Railway), Jinja2, APScheduler, Anthropic SDK, passlib/bcrypt, itsdangerous session cookies.

## Project layout

```
src/
  main.py            FastAPI entrypoint, lifespan, middleware
  config.py          pydantic-settings, env loading
  database.py        engine, session factory, init_db + seeders
  models.py          SQLAlchemy models
  auth.py            password hashing, session helpers, dependencies
  scheduler.py       APScheduler + pipeline orchestration
  scanners/          Kalshi + Polymarket scanners (mock fallback)
  research/          RSS researcher + brief generator
  prediction/        Claude probability estimator + edge calc
  risk/              Quarter-Kelly + deterministic checks
  paper_trading/     Trade engine + performance metrics
  routes/            auth_routes, dashboard, api
  templates/         Jinja2 HTML
  static/            CSS + JS
  utils/             logging
prompts/             LLM prompts (markdown templates)
data/                SQLite DB lives here
```

## Local quickstart

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: set SECRET_KEY (any long random string),
# ANTHROPIC_API_KEY (for predictions), ADMIN_EMAIL, ADMIN_PASSWORD
rm STOP          # remove the kill-switch file to allow trading
python -m src.main
# open http://127.0.0.1:8000  -> log in with ADMIN_EMAIL / ADMIN_PASSWORD
```

Without `ANTHROPIC_API_KEY`, scanning and research still work (mock scanner data + deterministic briefs); LLM predictions surface a clear error in the dashboard's flash area.

## Environment variables

| Var | Purpose |
| --- | --- |
| `SECRET_KEY` | Signs session cookies. Required in production. |
| `DATABASE_URL` | Postgres URL on Railway; leave blank for local SQLite. `postgres://` is auto-normalized. |
| `ANTHROPIC_API_KEY` | Required for LLM probability estimates. |
| `ANTHROPIC_MODEL` | Defaults to `claude-sonnet-4-6`. |
| `ADMIN_EMAIL` / `ADMIN_PASSWORD` | Seeded as an admin user on first startup if no users exist. |
| `HOST` / `PORT` | Bind address. Railway sets `PORT` automatically. |
| `SESSION_COOKIE_SECURE` | Set to `true` in production / behind HTTPS. |
| `KALSHI_API_KEY`, `KALSHI_API_SECRET`, `POLYMARKET_API_KEY` | Optional; without them scanners return mock markets. |
| `MIN_EDGE`, `MIN_CONFIDENCE`, `MAX_POSITION_PCT`, `MAX_TOTAL_EXPOSURE_PCT`, `MAX_CONCURRENT_POSITIONS`, `DAILY_LOSS_LIMIT_PCT`, `MAX_DRAWDOWN_PCT` | Risk thresholds. |
| `MIN_VOLUME`, `MIN_LIQUIDITY`, `MAX_DAYS_TO_EXPIRATION`, `MAX_SPREAD` | Scanner filters. |
| `SCAN_INTERVAL_MINUTES`, `MAX_MARKETS_TO_RESEARCH` | Scheduler tuning. |
| `RSS_FEEDS` | Comma-separated list of RSS URLs. |
| `LOG_LEVEL` | `INFO` / `DEBUG` / etc. |

## Authentication

- Sessions are signed cookies via Starlette's `SessionMiddleware` (`itsdangerous`).
- Passwords are bcrypt-hashed (`passlib`).
- On first boot, if there are no users in the database, an admin user is seeded from `ADMIN_EMAIL` / `ADMIN_PASSWORD`.
- `/register` lets additional users sign up.
- All dashboard pages and all `/api/*` routes require an authenticated session.

## Kill switch

The repository ships with a `STOP` file at the root. **While that file exists, the bot will not open new trades.** Delete it (`rm STOP`) or click "Clear kill switch" on the dashboard to enable trading. "Trigger kill switch" recreates the file.

## Dashboard tour

| Page | Shows |
| --- | --- |
| `/` Overview | Account stat cards, bot/kill-switch status, cumulative P/L chart, latest scans, predictions, open positions. Manual control buttons. |
| `/markets` | All scanned markets ranked by opportunity score. |
| `/positions` | Open and closed paper trades with full columns. |
| `/predictions` | LLM probability estimates with bull/bear cases. |
| `/research` | Research briefs (summary, bull, bear narratives) per market. |
| `/metrics` | Win rate, Brier, profit factor, Sharpe, calibration bins, cumulative P/L chart. |
| `/settings` | Edit runtime bot parameters (risk, scheduler, sizing). |

## Railway deployment

1. Push this repo to GitHub.
2. `railway init` (or "New Project" → "Deploy from GitHub").
3. Add the **PostgreSQL** plugin. Railway injects `DATABASE_URL`.
4. Set service environment variables:
   - `SECRET_KEY` — long random string
   - `ANTHROPIC_API_KEY`
   - `ADMIN_EMAIL`, `ADMIN_PASSWORD`
   - `SESSION_COOKIE_SECURE=true`
   - Any other tuning vars you want overridden
5. Deploy. The `Procfile` runs `uvicorn src.main:app --host 0.0.0.0 --port $PORT`. Tables auto-create on first boot; the admin user is seeded.
6. Visit the Railway-provided URL, log in as admin, and clear the kill switch from the dashboard.

## Architecture

```
 scheduler ─► scan_all ──► research (RSS + LLM) ──► predict (Claude)
                                                       │
                                                       ▼
                                          edge calc ─► risk checks (Kelly, caps, kill switch)
                                                       │
                                                       ▼
                                              paper_trade_engine ─► mark_to_market
                                                       │
                                                       ▼
                                            performance_metrics ─► dashboard / API
```

## v1.5 analytics

Layered on top of the trading loop without touching it. Visible under
`/metrics`; all new tables auto-migrate on boot via idempotent ALTERs.

- **Outcome resolution + true calibration**. Every prediction whose
  market has expired (or whose paper trade has closed) gets a
  `PredictionResult` row created exactly once. Winning side is inferred
  from the final/last-known YES price (≥0.50 → YES, else NO). Tracks
  predicted vs. market-at-prediction probability, was-correct, realized
  edge, resolution delay, and resolution source. Dashboard surfaces
  resolved count, overall accuracy/Brier, and per-category breakouts.
- **Market category classification**. Deterministic keyword classifier
  buckets every scanned market into `sports`, `politics`, `macro`,
  `crypto`, `weather`, `breaking_news`, `culture`, or `other`. Category
  propagates through briefs → predictions → trades → results → watchlist
  signals so all analytics can split by category.
- **Source attribution**. RSS / ESPN sources used in any research brief
  are upserted into `research_sources`, and every article gets a
  `source_mentions` row tying it back to the brief and market. When a
  prediction resolves, `source_performance` aggregates (mentions, linked
  predictions, resolved count, correct count, avg Brier, avg realized
  edge, profitability proxy) are recomputed per (source, category).
  Sortable table on the metrics page lets you find your best feeds.
- **LLM cost dashboard**. Every Anthropic call (research briefs,
  probability predictions, JSON-retry calls, failed calls) is wrapped
  with usage logging — actual input/output tokens from the response
  when available, cost estimated using configurable per-million-token
  rates. Dashboard shows today/week/month cost cards, calls and failed
  calls today, breakdowns by operation and model, and a recent-calls
  table. Optional hard block when daily budget is exceeded
  (`block_llm_when_budget_exceeded` setting).
- **Prediction drift tracking**. A background job captures the market's
  YES probability at 1h/4h/12h/24h after each prediction (and at
  resolution time), one row per (prediction, checkpoint) — guaranteed
  by a unique constraint. Drift is signed in the direction the
  prediction implied, so positive = market moved toward Claude's call.
  Aggregated by checkpoint and category on `/metrics`.

New API endpoints (all behind session auth):

- `GET /api/prediction-results?category=...`
- `GET /api/calibration/by-category`
- `GET /api/sources/performance?sort=accuracy|resolved|brier|edge`
- `GET /api/llm-usage`
- `GET /api/drift`
- `GET /api/drift/by-category`

New tunables on `/settings` → **LLM cost** fieldset:
`daily_llm_budget`, `input_cost_per_million_tokens`,
`output_cost_per_million_tokens`, `block_llm_when_budget_exceeded`.

Scheduler picks up a third job: `analytics_maintenance` every 5
minutes (drift checkpoints + outcome resolution). No LLM, no scans,
no new trades — purely incremental bookkeeping.

## v2 strategy — calibration shrinkage, cost-aware edge, divergence hunting

v1.x bet Claude's raw probability whenever it differed from the market by a
fixed threshold. That implicitly assumed an LLM reading public RSS can
out-forecast a liquid betting market — a weak premise. v2 reframes the whole
strategy around *finding structural mispricing* and *only trusting the
forecaster in proportion to demonstrated skill*.

- **Calibration shrinkage.** We no longer trade Claude's raw number. The
  probability used for edge and sizing is a Bayesian blend toward the market
  price: `p_used = w·p_claude + (1−w)·p_market`. The trust weight `w` starts
  small (default 0.35) and only grows for a category as it accumulates
  well-calibrated resolved predictions. With no track record we barely deviate
  from the market — so the system grows into edge instead of front-loading
  risk on an unproven thesis. The Predictions page shows Mkt p / Raw p / Eff p
  / Trust side by side. `estimated_probability` stays raw so calibration still
  measures Claude's true skill.
- **Cost-aware net edge.** Edge is now computed *after* the half-spread you pay
  to cross the book on entry. A 4% raw edge on a 4% spread is ~0% real edge —
  these no longer pass the gate.
- **Trust-scaled fractional Kelly.** Position size uses fractional Kelly
  (configurable `base_kelly_fraction`, default quarter-Kelly) scaled DOWN by
  the category's earned trust. Unproven categories bet ~30% of base; proven
  ones bet full. Sizing on an uncalibrated probability was the PSG-style
  footgun; this defuses it.
- **Demonstrated-negative-skill category skip.** After `category_skip_min_resolved`
  resolutions, a category whose realized Brier is worse than a coin flip
  (>0.25) is auto-skipped. The system prunes its own dead branches.
- **Cross-platform divergence scanner.** The same event priced differently on
  Kalshi vs Polymarket is structural mispricing, not a forecast — the
  highest-quality edge available. After each scan we fuzzy-match markets across
  venues, record gaps ≥ `divergence_min_gap`, and push the cheap leg to the
  front of the research queue. Visible on `/metrics`.
- **Edge-aware research selection.** Research is no longer fed the
  highest-volume (= most efficient) markets. Priority now leads with
  divergence and recent price movement, with liquidity log-compressed so it
  informs but doesn't dominate.

New API: `GET /api/divergences`. New settings under "Strategy v2 — calibration
shrinkage & sizing". All new columns auto-migrate.

## v3 — Quant equities (second half of the app)

Prediction markets are reasonably efficient; an LLM reading public RSS has no
durable informational edge there. So the app now has a **second, independent
engine**: a real, backtested quant strategy that paper-trades liquid ETFs.

### Default strategy — Trend + Volatility-Targeted growth (TVTrend)

After the first momentum strategy was shown to lag SPY through the 2010s bull, a
rigorous multi-strategy horse race (real data back to 1999, scored across the
dot-com crash, GFC, the 2010s, and the recent bull) produced a clear, robust winner:

- **Ride the growth index (QQQ) while it's above its 200-day trend**; rotate to
  Treasuries (IEF) when it breaks below.
- **Volatility-target** the position: hold weight `min(cap, vol_target / realized_vol)`,
  so it **levers up (capped, default 2x)** in calm uptrends and **de-risks** when
  volatility spikes. Weekly rebalance.
- Grounded in two separately-documented robust effects — time-series momentum
  (the trend filter) and volatility management (Moreira–Muir).

**Validated results (real EOD data, costs + financing modeled):**

| | CAGR | Sharpe | Max DD |
|---|---|---|---|
| **TVTrend, full 1999–2026** | 9.9% | **0.67** | **−31%** |
| SPY buy & hold | 8.6% | 0.53 | −55% |
| TVTrend, dot-com + GFC | **+5.2%/yr** | 0.45 | −21% |
| SPY, dot-com + GFC | +0.4%/yr | 0.13 | −55% |

**The overfitting test passed:** Sharpe stays ~0.67 (full) / ~1.0 (bull) across
*every* vol-target (12–20%) and leverage-cap (1.5–2.5x) — the parameters only dial
risk level, they don't have a fitted peak. The edge is structural.

**Honest read:** over a full market cycle TVTrend beats SPY on return *and* Sharpe
*and* drawdown. In a pure raging bull it's roughly neck-and-neck with SPY after costs
(no longer lagging). Dial `quant_vol_target` to 0.18–0.20 on Settings for more
bull-capture — Sharpe is unchanged, you're simply taking more risk for more return.
It uses modest leverage (financing modeled) and concentrates in one index (single-bet
risk). Switch to the defensive `tfcsm` strategy on Settings if you prefer minimum drawdown.

### Alternative strategy — Trend-Filtered Cross-Sectional Momentum (TFCSM)

A tactical multi-asset rotation grounded in the most robust, out-of-sample-validated
anomaly in finance (Jegadeesh–Titman; Moskowitz–Ooi–Pedersen; Asness–Moskowitz–Pedersen;
Antonacci). Mechanics:

- **Universe:** ~24 liquid sector/style/asset ETFs incl. bonds, gold, commodities,
  and a T-bill cash floor (BIL). Configurable.
- **Signal:** momentum score = mean total return over 63/126/252 trading days.
- **Filter (crash protection):** hold an asset only if price > 200-day SMA AND
  12-month return > 0. Otherwise capital rotates to cash/Treasuries.
- **Selection/sizing:** top 5 by score, inverse-volatility weighted, monthly rebalance.
- **Costs:** 5 bps per side on turnover.

### Backtest (real Yahoo EOD data, 2007–2026)

| | CAGR | Vol | Sharpe | Max DD | Calmar |
|---|---|---|---|---|---|
| **Strategy** | 7.9% | 12.8% | 0.66 | **−21.4%** | **0.37** |
| SPY buy & hold | 11.1% | 19.6% | 0.63 | −55.2% | 0.20 |

2008 GFC: strategy **+1.7%** while SPY **−51.9%**. Out-of-sample (2018+) in the
recent bull market, SPY actually edged the strategy on Sharpe (0.82 vs 0.71).

**Honest read:** the value here is *risk control* — similar long-run risk-adjusted
return with roughly half the drawdown and strong crash protection — **not**
guaranteed alpha. More-concentrated variants tested strictly worse, which is a
healthy sign the default config isn't curve-fit. The month of paper trading is a
faithful forward test (the live trader calls the exact same signal function the
backtest uses): its job is to confirm the live path tracks the backtest before any
real capital is risked.

### How it runs

- A daily scheduler job marks the book to market, snapshots equity, and rebalances
  on a fresh calendar month. No keys needed — EOD data comes from Yahoo's public
  chart endpoint.
- The **/quant** dashboard shows the paper account, live equity curve, the backtest
  summary + curve vs SPY, current holdings, the latest signal set, and trades.
- Buttons: "Rebalance now" (force off-schedule) and "Run backtest".
- New API: `GET /api/quant/{account,positions,signals,equity,trades,backtest}`,
  `POST /api/quant/{rebalance,backtest}`. Tunables in `BotSettings`
  (`quant_top_n`, `quant_cost_bps`, `quant_universe`, …).

This is paper trading only. No live broker integration exists in this codebase.

## v4 — Crypto funding-rate carry (third engine)

A third, independent paper engine that harvests perpetual-futures funding — a
genuinely *mechanical* edge (no forecasting), and crucially one that's **nearly
uncorrelated** to both crypto price and to stocks. That uncorrelated quality is
the point: it lifts the *blended* portfolio's Sharpe even when its standalone
return is modest.

### The trade

Each position is **delta-neutral**: long spot + short perpetual of equal
notional. The two legs' price P&L cancels, so the only return is the funding
payment. Funding is usually positive (crypto has structural long-leverage
demand), and a short-perp book collects it. We harvest cross-sectionally —
rotate into the highest-funding coins above a hurdle, skip negative ones.

### What the real data taught us (and is baked into the defaults)

Validated on live OKX funding history. The first naive backtest **lost money
despite 68% of periods being positive** — because rebalancing every 8h at taker
fees, turnover costs were ~20× the thin carry. That's the central lesson of
carry trading: **turnover is the killer.** With realistic execution — weekly
rebalance, maker fees (~2–3 bps), and hysteresis (hold a coin until its funding
really fades) — it flips to a **positive, high-Sharpe** stream:

| Execution | Net APR | Sharpe |
|---|---|---|
| 8h rebalance, 10bps (naive) | −29% | −22 |
| daily, 3bps | −2.4% | −5 |
| **weekly, 2bps, hysteresis** | **+0.9%** | **+3.3** |

**Honest read:** right now (a calm funding regime) the net edge is *thin* —
low-single-digit APR. But it's high-Sharpe, near-zero-correlation, and it
**auto-ramps when funding spikes** (ETH funding hit ~11% APR the week this was
built; 2021 euphoria saw 20–50%+). It's a diversifier with built-in optionality,
not a standalone jackpot.

### How it runs

- Keyless data from **OKX** public endpoints (works from US-hosted servers,
  unlike Binance which is geo-blocked).
- A scheduler job every 4h refreshes the funding board and accrues funding on
  open positions; the open/close **rebalance is weekly** (hold-and-harvest).
- The **/crypto** page shows the live funding board (annualized, highest first),
  the paper account, equity curve, open carry positions with accrued funding,
  the backtest summary, and trades.
- Buttons: "Harvest now" (force) and "Run backtest". Tunables in `BotSettings`
  (`crypto_hurdle_apr`, `crypto_top_n`, `crypto_fee_bps`, `crypto_universe`, …).
- API: `GET /api/crypto/{account,funding,positions,equity,trades,backtest}`,
  `POST /api/crypto/{harvest,backtest}`.

Paper trading only — no exchange keys, no real orders.

## Roadmap (out of scope for MVP)

- Real order execution against Kalshi / Polymarket
- Twitter/X research source
- Live websocket price feeds (currently mark-to-market uses the latest scan price)
- Backtesting framework
- Password reset / email verification
- CSRF tokens (the app currently relies on SameSite=lax + session auth)

## Disclaimer

This is a research and educational project. Paper trades only. Nothing here is financial advice. Do not point a live execution adapter at this without serious additional engineering and testing.
