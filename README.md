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

## Roadmap (out of scope for MVP)

- Real order execution against Kalshi / Polymarket
- Twitter/X research source
- Live websocket price feeds (currently mark-to-market uses the latest scan price)
- Backtesting framework
- Password reset / email verification
- CSRF tokens (the app currently relies on SameSite=lax + session auth)

## Disclaimer

This is a research and educational project. Paper trades only. Nothing here is financial advice. Do not point a live execution adapter at this without serious additional engineering and testing.
