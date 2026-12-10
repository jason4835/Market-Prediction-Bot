# Market Prediction Bot

A paper-trading research app with three strategies, and a locked out-of-sample evaluation for each one. Nothing in this repository sends a live order.

| Strategy | What it trades | Locked result |
| --- | --- | --- |
| LLM probability bot | Kalshi and Polymarket contracts, sized with fractional Kelly | On 278 contracts resolved from 2026-02-01 through 2026-12-07, price-blind Claude has Brier 0.285. The market has Brier 0.165. A coin flip has Brier 0.250. The production prompt, which is shown the price, has Brier 0.186. |
| QQQ trend and vol target | QQQ when it is above a moving average, scaled to a volatility target, otherwise intermediate Treasuries | On 2,745 trading days from the 2016-01-08 return through 2026-12-08, the selected rule has CAGR 14.2%, excess Sharpe 0.78, and max drawdown -24.7%. Buy-and-hold QQQ has 19.0%, 0.79, and -35.1%. The Sharpe, CAGR, and drawdown gaps versus QQQ have 95% intervals that include zero. |
| Crypto funding carry | Long spot and short the USD-margined perpetual | On the 2023-01-01 to 2026-11-30 test (1,430 UTC days), the selected ETH book with a 10% entry hurdle has CAGR 6.4%, excess Sharpe 3.17 (interval 1.06 to 5.16), and max drawdown -0.23%. Cash at the T-bill has CAGR 4.6%. Buy-and-hold BTC has CAGR 38.3%. |

Every number in this file comes from `docs/market_results.json`, `docs/results.json`, or `docs/carry_results.json`, which the study commands write from the cached data. Percentages are rounded to one decimal. Sharpes are rounded to two decimals unless a gap needs a third. Brier scores are rounded to three decimals. The charts under `docs/figures/` are the PNGs those same commands write.

## What the three strategies are

**Prediction markets.** The app scans Kalshi and Polymarket, builds a research brief from RSS and ESPN, and asks Claude (`claude-sonnet-4-6`) for a probability. That probability is shrunk toward the market price. If the edge after the spread clears 4 percent, the bot sizes a paper position with quarter Kelly, capped at 5 percent of the paper bankroll. A yes bet is sized with the yes probability. A no bet is sized with the probability of no. A `STOP` file in the repo root blocks new prediction-market trades until it is removed.

**QQQ trend plus vol target.** When QQQ is above its moving average, the rule holds `min(cap, vol_target / realized_vol)` in QQQ and parks the rest in IEF. Below the average it holds IEF. Realized vol is the sample standard deviation of the last 21 daily returns, annualized. Parameters were chosen only on data ending 2016-01-07. The winner is a 200-day average, a 20% vol target, and a 1.0 leverage cap.

**Funding carry.** The book is long the spot coin and short the USD-M perpetual for the same dollar notional. Price moves cancel except for the basis. The short receives funding when the rate is positive and pays it when the rate is negative. The signal is the mean of the last 21 settled rates, annualized with 3 times 365. The position chosen at a settlement earns the next settlement. Validation picked ETH only, with a 10% entry hurdle.

The dashboard can paper-trade all three. The tables below are the offline studies, which use fixed configs and cached data. The dashboard backtests are separate runs. Use the study commands for the numbers in this file.

## Architecture

The web app is FastAPI. Session auth, Jinja templates, and a SQLite database (Postgres if `DATABASE_URL` is set) live under `src/`. A background scheduler runs the paper books. The three locked studies are separate command-line modules. They read caches, write JSON and PNGs, and do not use the network unless you pass `--refresh` or, for the market study, `--expand` or `--study`.

```mermaid
flowchart TB
  subgraph app [Paper app]
    sched[Scheduler]
    sched --> scan[Kalshi and Polymarket scanners]
    scan --> brief[RSS and ESPN briefs]
    brief --> llm[Claude probability]
    llm --> size[Shrink toward the market, then quarter Kelly]
    size --> pbook[Prediction paper book]
    sched --> qbook[QQQ trend paper book]
    sched --> cbook[Funding-carry paper book]
  end
  subgraph studies [Locked studies]
    prices[data/prices] --> evaluation[python -m src.evaluation]
    carrycache[data/carry] --> carrystudy[python -m src.carry]
    resolved[data/markets] --> marketstudy[python -m src.markets]
  end
  evaluation --> docs[docs JSON and docs/figures PNG]
  carrystudy --> docs
  marketstudy --> docs
```

Scheduler jobs, from `src/scheduler.py`:

| Job | Cadence | What it does |
| --- | --- | --- |
| Full cycle | `SCAN_INTERVAL_MINUTES`, default 15 | Scan, research, estimate a probability, size, and mark the prediction book |
| Quick refresh | 2 minutes | Scan, settle, and mark to market |
| Analytics | 5 minutes | Drift checkpoints and resolution of expired rows |
| Quant | 12 hours | Paper rebalance of the QQQ book |
| Crypto | 4 hours | Paper rebalance of the funding-carry book |

The full cycle and the quick refresh skip work while the settings row has the bot paused. New prediction trades also stop while `STOP` exists, which `src/risk/validate_risk.py` checks before a fill.

Pages, all behind the admin login: overview, markets, positions, predictions, research, watchlist, metrics, quant, crypto, and settings.

The live quant page reruns a backtest of the parameters saved in settings. Default settings match the validation pick: 20% vol target, 1.0 cap, 200-day average, 21-day vol, 5 bps commission plus 2 bps slippage. That page uses a lagged BIL cash rate, or 1% a year before BIL exists. The locked study uses lagged `^IRX`. Prefer `python -m src.evaluation` for the QQQ table.

The live crypto page paper-trades a funding carry from the short public OKX history, with its own hurdle and fee settings in `src/crypto/strategy.py`. The locked study uses the Binance archive in `data/carry/panel.csv`. Prefer `python -m src.carry` for the carry table.

Shared math: `src/evaluation/signals.py` is the trend rule used by both the locked study and the quant paper book. `src/risk/kelly.py` is the fractional Kelly function used by the live risk check and by `src/markets/kelly.py`.

## How to run

Python 3.12. GitHub Actions runs format, lint, types, and tests on that version.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m src.main
```

Open `http://127.0.0.1:8000` and sign in with `ADMIN_EMAIL` / `ADMIN_PASSWORD`.

| Variable | Role |
| --- | --- |
| `SECRET_KEY` | Signs the session cookie. The sample value is a placeholder. |
| `DATABASE_URL` | Postgres URL. Empty uses SQLite at `data/bot.db`. |
| `ANTHROPIC_API_KEY` | Live LLM calls. Empty skips probability estimates. |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | First-boot admin, if the user table is empty. |
| `KALSHI_API_KEY`, `KALSHI_API_SECRET`, `POLYMARKET_API_KEY` | Optional. Scanners fall back when they are empty. |

No live API key is stored in the repo. `.env.example` contains placeholders only.

Reproduce the three studies from the caches. These commands do not call an exchange or an LLM.

```bash
python -m src.evaluation
python -m src.markets
python -m src.carry
```

`python -m src.evaluation` reads `data/prices/` and rewrites `docs/results.json` plus the equity figures. `python -m src.markets` reads `data/markets/` and rewrites `docs/market_results.json` plus the contract figures. `python -m src.carry` reads `data/carry/panel.csv` and rewrites `docs/carry_results.json` plus the carry figures.

```bash
python -m src.evaluation --refresh
python -m src.carry --refresh
python -m src.markets --expand
python -m src.markets --study
```

`--refresh` redownloads prices or the funding archive. If the Yahoo chart call fails, the equity loader tries Stooq. A Stooq file is an unadjusted close, and `data/prices/manifest.json` records which source each ticker used. The committed price files are Yahoo adjusted closes. `--expand` downloads more resolved contracts and keeps rows already in the cache. `--study` calls the API only for arm outputs that are not already cached, and it stops if the estimated spend would pass `study_budget_usd` in `config/markets.toml` (14.50).

Tests, lint, and types:

```bash
pip install -r requirements-dev.txt
ruff format --check src tests
ruff check src tests
mypy
pytest
```

`mypy` is configured for `src/evaluation` and `src/carry`.

## Prediction markets: Claude against the market

This scores `claude-sonnet-4-6` on resolved Kalshi and Polymarket contracts. The scored sample is every cached contract that resolved on or after the January 2026 training-data cutoff. The price is the last quote at or before 24 hours before resolution, no older than 48 hours, between 0.05 and 0.95, volume at least 500, one contract per event. Anthropic's reliable knowledge cutoff for this model is August 2025. Contracts that resolved inside that window are cached and were not sent to Claude.

278 contracts resolved from 2026-02-01 through 2026-12-07. Sources: Polymarket 158, Kalshi 120. Categories: sports 79 (28.4 percent), politics 65 (23.4 percent), weather 53 (19.1 percent), other 30 (10.8 percent), macro 28 (10.1 percent), culture 12 (4.3 percent), breaking news 7 (2.5 percent), crypto 4 (1.4 percent). No category is above 30 percent. Crypto stays small because hourly Kalshi crypto contracts are not open 24 hours before they settle, so they fail the horizon filter.

Every arm below is scored on these same 278 contracts. The market Brier is 0.165 and the coin-flip Brier is 0.250. Market log loss is 0.498. Coin log loss is 0.693. Market minus coin is -0.085. A cluster bootstrap that resamples (resolution date, category) groups, 2,000 draws, 167 clusters, has a 95 percent interval of -0.119 to -0.047. A cluster-robust Diebold-Mariano statistic on the paired Brier loss is -4.33, two-sided normal p-value 0.000015. An iid version of the same gap is in the paired-bootstrap figure below, interval -0.109 to -0.061. The market beats a coin flip on both intervals.

The production arm uses `prompts/probability_estimation_prompt.md`. It shows the yes price and tells the model to anchor on that price. The other arms use one matched template. The price line is either the yes price or the word "withheld", and the instructions do not change. News is a deterministic brief built from Google News RSS headlines. The query covers the 14 days before the forecast, and any headline without a timestamp, or with a timestamp after the forecast, is dropped before the brief is written. The no-news arms use the same empty brief the app uses when no article survives. `blind_base_rate` is the price-blind news prompt with an extra instruction to start from a base rate. Self-consistency is five independent draws of the price-blind news prompt. The Messages API in the installed SDK rejects a temperature field, so every draw uses the server default. Outputs, prompt hashes, and token counts are in `data/markets/llm_forecasts.json` and `data/markets/llm_ablations.json`.

| Arm | What the model saw | Brier | Log loss | Minus market | 95 percent cluster interval | DM p |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Market price | | 0.165 | 0.498 | | | |
| Coin flip | | 0.250 | 0.693 | | | |
| App prompt | Price shown, told to anchor, news if any | 0.186 | 0.555 | +0.021 | +0.002 to +0.039 | 0.030 |
| Matched, price shown, news | Price shown, news if any | 0.191 | 0.577 | +0.026 | +0.006 to +0.047 | 0.008 |
| Matched, price shown, no news | Price shown, empty brief | 0.211 | 0.637 | +0.047 | +0.022 to +0.069 | 0.000077 |
| Matched, price withheld, news | No price, news if any | 0.285 | 0.834 | +0.120 | +0.073 to +0.164 | 9e-7 |
| Base rate, price withheld, news | No price, news, base-rate instruction | 0.284 | 0.835 | +0.120 | +0.074 to +0.159 | 2e-7 |
| Matched, price withheld, no news | No price, empty brief | 0.325 | 0.962 | +0.161 | +0.101 to +0.209 | 3e-8 |

A positive difference means the model has a higher Brier than the market. The interval resamples clusters of (resolution date, category). The DM column is the two-sided normal p-value from a cluster-robust variance of the mean paired Brier loss. An iid DM p-value and a date-only block bootstrap are stored next to these numbers in `docs/market_results.json`.

Price-blind Claude has a higher Brier than the market on every price-blind arm, and a higher Brier than a coin flip. The price-blind news arm minus the coin is +0.035, cluster interval +0.002 to +0.071. Showing the price cuts the Brier from 0.285 to 0.191 when news is held fixed, and from 0.325 to 0.211 when the brief is empty. The production prompt, which shows the price and says to anchor on it, is the lowest model Brier at 0.186, and its interval versus the market still sits above zero. The forecasts with a lower Brier than a coin flip are the ones that were allowed to see the price.

Five draws of the price-blind news prompt leave that gap in place. The mean, the median, and the extremized aggregate (sigmoid of the mean logit) each have Brier 0.287. 236 of the 278 contracts have no measurable spread across the five draws. The other 42 have mean spread 0.030 and mean squared error 0.269, against 0.290 where the draws matched. The correlation of spread with squared error is -0.018, cluster interval -0.103 to +0.084. The slope interval also includes zero. Spread in this sample does not line up with error.

A walk-forward logistic pools the market logit and the Claude logit. It fits only on contracts that had already resolved before the forecast, with the same ridge penalty as the category logistic and a minimum of 40 prior outcomes. 236 contracts are scored. For the price-blind news probability, the pool Brier is 0.201, the raw market on those rows is 0.171, and a market-only logistic is 0.202. Pool minus market is +0.030, cluster interval +0.006 to +0.050, cluster DM p-value 0.012. Pool minus the market-only logistic is -0.001, interval -0.005 to +0.003, p-value 0.55. That second interval includes zero. The mean fitted coefficient on the Claude logit is 0.107 and on the market logit is 0.288. Adding the price-blind forecast leaves the market price as the better quote.

The same pool with the production-prompt probability has Brier 0.192 against the market's 0.171 (difference +0.022, interval +0.001 to +0.039, p-value 0.036) and against the market-only logistic's 0.202 (difference -0.010, interval -0.014 to -0.003, p-value 0.00035). The mean fitted coefficient on the Claude logit is 0.191 and on the market logit is 0.242. The anchored probability has a lower Brier than that market-only logistic, and a higher Brier than the market price.

Power uses the observed standard deviation of the paired Brier loss difference, a two-sided 5 percent test, and 80 percent power. For a 0.005 edge the app prompt needs about 6,514 contracts under an iid calculation and 8,215 after multiplying by its cluster design effect of 1.26. For a 0.01 edge those figures are 1,629 and 2,054. The price-blind news arm is noisier (design effect 1.97): about 26,637 and 52,360 contracts for a 0.005 edge, and 6,660 and 13,090 for a 0.01 edge. This sample is large enough to detect the gaps in the table. A 0.005 Brier edge is still outside its power.

The article audit covers all 278 contracts. Of the relevant headlines returned by the query, 1,568 had a timestamp after the forecast and were dropped, and none were missing a timestamp. 2,557 were kept. A second pass over the cache found no kept headline whose timestamp was after the forecast. 245 contracts had at least one kept headline. 33 had none. Zero question texts matched a list of phrases that assert an outcome ("resolved yes", "the outcome was", and similar). That list does not prove a title is free of hints.

### No-side Kelly sizing

Quarter Kelly on the production prompt, shrunk toward the market with the bot's trust rule, a 4 percent minimum edge, and a 5 percent position cap, placed 30 trades. 12 won. The final paper bankroll is 0.929. The worst peak-to-trough drawdown is 0.331.

A no-side bet is sized with the probability of no, against the no ask (one minus the yes bid). A yes bet is sized with the yes probability, against the yes ask. `src/markets/kelly.py` and the live check in `src/risk/validate_risk.py` both do this. Stake is reserved at cost until `resolution_time`, so a later bet is sized without an outcome that has not settled. Kalshi rows pay the July 2026 taker fee. Polymarket rows pay no fee in this cache and an assumed 1 cent half-spread. A book that trusts the market and does not trade stays at 1.00.

The same function scores two comparators that the equity chart draws next to the production prompt. The category-logistic book, same costs and same Kelly rules, placed 150 trades, won 24, and finished at 0.293 with a worst drawdown of 0.821. The coin-flip book placed 230 trades, won 55, and finished at 0.069 with a worst drawdown of 0.963.

Token totals in the caches, priced at the published Sonnet 4.6 rates of $3 and $15 per million, are 162,038 input and 92,284 output for the production prompt, and 1,014,579 input and 232,370 output for the other arms. The estimated spend is $8.40. The run stopped on the cache, not on the $14.50 guard.

![Calibration of the market, the category logistic, and the production prompt](docs/figures/market_calibration.png)

![Paired contract-level bootstrap of Brier differences. This resamples contracts independently. The cluster intervals in the table are wider.](docs/figures/market_brier_difference.png)

![Calibration by prompt arm on the same 278 contracts](docs/figures/market_arm_calibration.png)

![Brier minus the market, cluster bootstrap intervals by resolution date and category](docs/figures/market_arm_brier.png)

![Paper bankroll after fees and the spread. The green line is the production prompt after the no-side sizing fix.](docs/figures/market_kelly_pnl.png)

The category logistic in the same results file is a separate model from the pool above. On 249 post-cutoff contracts its Brier is 0.222 against the market Brier of 0.168, difference +0.053, iid interval +0.032 to +0.074.

## QQQ: locked test, 2016 to 2026

Test window: the equity curve starts at 1 on 2016-01-07, the first return is 2016-01-08, and the last return is 2026-12-08 (2,745 trading days). The position for each day is chosen at the previous close. Costs are 5 bps commission plus 2 bps slippage on one-way turnover. Borrowing above 100% gross pays the lagged T-bill rate plus 1% a year. The selected rule uses a 1.0 leverage cap, so gross exposure stays at or below 100%.

Parameters were chosen only on the validation window (returns ending 2016-01-07, 1,010 days). The selection rule was maximum validation excess Sharpe, then a shallower validation drawdown, then a lower leverage cap, then a lower vol target, then a shorter moving average. The winner was a 200-day average, a 20% vol target, and a 1.0 leverage cap. Its validation excess Sharpe was 1.02. On the test it is 0.78.

| Book | CAGR | Excess Sharpe | Max drawdown | Vol |
| --- | ---: | ---: | ---: | ---: |
| Trend vol-target (selected) | 14.2% | 0.78 | -24.7% | 15.6% |
| Vol target, trend filter off | 16.8% | 0.84 | -31.7% | 17.7% |
| Buy and hold QQQ | 19.0% | 0.79 | -35.1% | 22.5% |
| Buy and hold SPY | 14.7% | 0.73 | -33.7% | 17.8% |
| 60/40 QQQ/IEF | 12.0% | 0.74 | -28.1% | 13.5% |
| Ridge, walk-forward | 9.1% | 0.45 | -37.3% | 18.1% |
| Ridge, frozen at test start | 8.3% | 0.50 | -20.7% | 12.9% |
| Random, mean of 50 paths | 7.1% | 0.36 | -33.2% | 16.6% |
| Persistence (sign of last week) | 3.2% | 0.13 | -47.0% | 15.5% |

Excess Sharpe is `mean(daily return - lagged T-bill) / sample standard deviation of that excess * sqrt(252)`.

Reading the table:

- The selected rule's CAGR is 14.2% and QQQ's is 19.0%. Excess Sharpe is 0.78 against 0.79. Max drawdown is -24.7% against -35.1%.
- Against SPY the rule is close on CAGR (14.2% against 14.7%), a bit higher on Sharpe (0.78 against 0.73), and shallower on drawdown.
- Switching the trend filter off, with the same vol target and cap, has test CAGR 16.8% and excess Sharpe 0.84. That variant was not eligible for selection. It is an ablation. QQQ's CAGR is still higher.
- Across all 27 pre-specified configs, test CAGR stayed below QQQ. The best test CAGR in the grid was 18.2% (150-day average, 20% vol target, cap 2.0). Test excess Sharpe ranged from 0.57 to 0.82. The 0.82 config is that same row, and it was not the validation winner.
- Costs on the selected rule remove 0.25 percentage points of CAGR (14.40% with zero cost, 14.15% with costs). One-way turnover is 3.1 times equity per year.
- Persistence and the mean of 50 random paths both finish below the index and below the trend rule.
- The weekly ridge model has a higher error than predicting zero. On 549 test weeks, MAE is 0.02160 against 0.02142 for a forecast of 0. RMSE is 0.0290. Correlation with realized excess is -0.04. Directional accuracy is 51.5%, against 51.2% for persistence. Trading the sign (QQQ if the prediction is positive, otherwise IEF) earns 9.1% CAGR and 0.45 excess Sharpe. Alpha was 10, chosen by validation RMSE.

![Test equity curves versus baselines](docs/figures/test_equity_curves.png)

![Test drawdowns](docs/figures/test_drawdowns.png)

![Test excess Sharpe](docs/figures/test_excess_sharpe.png)

![Predicted versus realized weekly excess, and the error histogram](docs/figures/prediction_error.png)

![Mean absolute ridge coefficient by feature](docs/figures/feature_importance.png)

The prediction scatter is the model result in one picture. Forecasts sit near zero while realized weekly excess moves several percent. The coefficient chart is the same fact in another form: after standardization, slopes are a few tenths of a percent. Green bars are a positive mean coefficient across test-window refits. Red bars are negative. The chart records the size of that fit.

The checks below use the same locked rule and the same 27 configs. They do not pick a new winner from the test window.

### Uncertainty on the locked test

Stationary block bootstrap, mean block 21 trading days, 2,000 resamples, seed 0. The interval is the 2.5 and 97.5 percentiles. The point is the original sample, not the bootstrap mean. Paired intervals use the same resampled dates for the rule and for QQQ.

| Book | Excess Sharpe | CAGR | Max drawdown |
| --- | --- | --- | --- |
| Trend vol-target | 0.78 (0.23 to 1.34) | 14.2% (4.9% to 23.9%) | -24.7% (-40.5% to -15.6%) |
| Buy and hold QQQ | 0.79 (0.29 to 1.35) | 19.0% (6.4% to 32.9%) | -35.1% (-54.7% to -21.6%) |
| Buy and hold SPY | 0.73 (0.21 to 1.33) | 14.7% (4.7% to 25.1%) | -33.7% (-50.8% to -16.9%) |
| Vol target, trend filter off | 0.84 (0.30 to 1.42) | 16.8% (6.2% to 27.9%) | -31.7% (-45.1% to -17.7%) |

Rule minus QQQ, same resamples:

| Gap | Point | 95% interval |
| --- | ---: | --- |
| Excess Sharpe | -0.005 | -0.35 to 0.31 |
| CAGR | -4.9 percentage points | -13.2 to +2.4 |
| Max drawdown | +10.4 percentage points | -3.5 to +24.0 |

A positive drawdown gap means the rule's loss from its peak was smaller. All three intervals include zero. On this window the point estimates sit inside the noise around QQQ.

![Bootstrap intervals for test excess Sharpe](docs/figures/sharpe_intervals.png)

### Multiple testing across the 27 configs

Average pairwise correlation of the 27 excess-return streams on the validation window is 0.94, so these are not 27 independent strategies.

Deflated Sharpe ratio, Bailey and Lopez de Prado. The Sharpe inside the formula is the non-annualized excess Sharpe (mean over standard deviation with divisor T, not T-1). Skewness and kurtosis are the raw moments of that excess. The hurdle is the expected maximum Sharpe under a null of zero skill, using N=27 and the cross-sectional variance of the 27 validation Sharpes. Annualized figures below are the per-day Sharpe times sqrt(252).

| | |
| --- | ---: |
| Validation Sharpe, annualized | 1.02 |
| Hurdle Sharpe, annualized | 0.21 |
| Variance of the 27 annualized Sharpes | 0.010 |
| Skewness | -0.33 |
| Kurtosis | 4.62 |
| Deflated Sharpe ratio | 0.946 |
| Probabilistic Sharpe versus zero, same window | 0.978 |

0.946 is the estimated probability that the true validation Sharpe exceeds zero after that hurdle. It is just short of 0.95. The hurdle is low because the 27 Sharpes barely differ. This calculation compares the rule to zero. The paired interval above is the comparison with QQQ.

On the test window the same probability versus zero is 0.994, and versus the validation hurdle it is 0.969. A long equity book in this sample clears zero. The comparison that matters is the paired interval above.

Probability of backtest overfitting, combinatorially symmetric cross-validation on the 27 validation excess-return streams. 16 contiguous slices, all 12,870 choices of 8 slices as the in-sample half. For each split the in-sample Sharpe winner's out-of-sample rank is scored as a mid-rank between 0 and 1. PBO is the fraction of splits where that rank is below one half.

PBO is 0.373. Mean logit of the rank is 0.32. The usual worry line is 0.5. This search stays under it. The splits are rearrangements of the validation window, not the locked test.

Hansen's SPA test, and the conservative full-recentered version that plays the role of a studentized White reality check. The loss differential is each config's daily return minus QQQ. The statistic is the maximum studentized mean, floored at zero. Critical values are a stationary bootstrap with the same block length and 2,000 draws.

On the validation window the best config's average return was 0.2 percentage points a year below QQQ, so the statistic is 0 and every p-value is 1. On the test window the best of the 27 was 1.2 percentage points a year below QQQ. The statistic is again 0 and the consistent and upper p-values are 1. Every config had a lower average return than buy-and-hold QQQ, in the search window and on the locked test. SPA tests mean return.

### History that includes 2000 to 2002 and 2008

QQQ is listed from 10 March 1999, so both crashes are on QQQ itself. IEF is not listed until 30 July 2002. Before that, the defensive sleeve is VFITX (Vanguard Intermediate-Term Treasury Investor shares, adjusted close, dividends reinvested), and cash only if VFITX is not tradable yet. On any day IEF is tradable, the sleeve is IEF. The signal still uses only QQQ. VFITX is a mutual fund with one NAV a day.

Two uses of that history:

The frozen rule is the validation winner (200-day average, 20% vol target, cap 1.0) run from the first valid signal, 2000-01-07, through 2026-12-08 (6,770 days). Years before 2012 were not used to choose it. This is a backward holdout: the rule was chosen later, with knowledge that those crashes had happened.

The proxy lock chooses among the same 27 configs on ^NDX and VFITX from 1992-01-02 through 1999-12-31, with the same rank rule, then trades QQQ from 2000-01-07. ^NDX is a price index, so that selection Sharpe omits dividends. The cash rate is lagged ^IRX, which is carried back to 1990-01-02 for this window only. The winner was again a 200-day average, a 20% vol target, and a cap of 1.0. Selection excess Sharpe was 0.90, CAGR 21.5%, max drawdown -18.4%. Because the winner matches the validation rule, the QQQ path from 2000 is the frozen path.

| | CAGR | Excess Sharpe | Max drawdown |
| --- | ---: | ---: | ---: |
| Frozen rule, 2000-01-07 to 2026-12-08 | 11.1% | 0.66 | -24.7% |
| Buy and hold QQQ | 8.8% | 0.38 | -83.0% |
| Buy and hold SPY | 8.2% | 0.41 | -55.2% |

Paired bootstrap versus QQQ, same block and 2,000 draws: Sharpe +0.284 (from -0.058 to +0.615), CAGR +2.4 percentage points (from -6.2 to +10.7). Both include zero. The drawdown gap is +58.3 percentage points. The bootstrap interval for that gap runs from +9.2 to +57.9 and the point estimate sits just above it. Resamples seldom rebuild the one crash that took QQQ down 83%, so the size of the gap is not well measured. The interval stays positive.

Subperiods are scored on their own daily returns. Drawdown is from the peak inside the window, not from a peak that fell in an earlier window. The 2016 to 2026 row is a slice of the continuous book (2,749 days), separate from the locked test (2,745 days, a fresh entry). That is why this row is 13.5% and 0.74 while the locked test is 14.2% and 0.78.

| Window | Role for the frozen rule | Rule CAGR | Rule Sharpe | Rule DD | QQQ CAGR | QQQ Sharpe | QQQ DD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2000-2002 | prior holdout | 6.5% | 0.30 | -17.2% | -33.0% | -0.59 | -83.0% |
| 2003-2006 | prior holdout | 7.9% | 0.43 | -13.6% | 15.9% | 0.76 | -17.3% |
| 2007-2009 | prior holdout | 13.6% | 0.79 | -15.3% | 2.4% | 0.16 | -53.4% |
| 2010-2011 | prior holdout | -0.6% | 0.04 | -17.2% | 11.5% | 0.61 | -16.1% |
| 2012-2015 | selection window | 16.2% | 1.15 | -14.2% | 20.5% | 1.32 | -13.9% |
| 2016-2026 | after selection | 13.5% | 0.74 | -24.7% | 18.3% | 0.76 | -35.1% |

The rule was positive in 2000 to 2002 while QQQ compounded at -33.0%, and in 2007 to 2009 it made 13.6% with a -15.3% drawdown against QQQ's -53.4%. It gave that back in the rebounds, including 2010 to 2011, when the rule's CAGR was -0.6% and QQQ's was 11.5%.

Walk-forward uses only QQQ, IEF, and VFITX before IEF, and re-selects before each block. Blocks start in January 2004, 2008, 2012, 2016, 2020, and 2024. Selection uses every day from the first valid signal up to the day before the block, and the book is not restarted at the boundary. Stitched out-of-sample length is 5,770 days.

| | CAGR | Excess Sharpe | Max drawdown |
| --- | ---: | ---: | ---: |
| Walk-forward | 8.5% | 0.66 | -22.2% |
| QQQ over the same days | 14.3% | 0.64 | -53.4% |

Sharpe gap +0.013 (from -0.311 to +0.359). CAGR gap -5.8 percentage points (from -12.9 to +1.5). Drawdown gap +31.2 percentage points (from +6.8 to +44.1). The shallower drawdown is the one gap whose interval excludes zero. The search keeps the 200-day average and a 10% vol target. The validation winner uses a 20% vol target.

| Test block | Chosen target, cap | Selection Sharpe | Rule CAGR | Rule Sharpe | Rule DD | QQQ CAGR | QQQ Sharpe | QQQ DD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2004-2007 | 10%, 1.0 | 0.89 | 4.6% | 0.16 | -11.0% | 7.7% | 0.33 | -17.3% |
| 2008-2011 | 10%, 1.0 | 0.49 | 7.9% | 0.76 | -9.7% | 4.5% | 0.28 | -49.4% |
| 2012-2015 | 10%, 1.5 | 0.60 | 9.6% | 0.91 | -10.3% | 18.5% | 1.20 | -13.9% |
| 2016-2019 | 10%, 1.0 | 0.69 | 11.6% | 1.00 | -9.9% | 20.9% | 1.13 | -22.8% |
| 2020-2023 | 10%, 2.0 | 0.75 | 7.8% | 0.55 | -22.2% | 17.4% | 0.66 | -35.1% |
| 2024-2026 | 10%, 2.0 | 0.72 | 10.0% | 0.52 | -7.7% | 18.8% | 0.70 | -22.8% |

The 2008 to 2011 block is the one fold where the rule leads QQQ on CAGR, Sharpe, and drawdown. Every later block trails on CAGR.

![Full history, frozen rule and QQQ](docs/figures/full_history_equity.png)

![Walk-forward equity](docs/figures/walk_forward_equity.png)

![Subperiod excess Sharpe, frozen rule](docs/figures/subperiod_sharpe.png)

### Regimes, exposure, and alpha

On the locked test the rule's average weight was 77% QQQ and 23% IEF.

A day is bull if the prior 252-day QQQ price return was positive, and bear if it was negative. High vol means the prior 21-day realized vol was at or above the median of that same series on the validation window, which is 13.7%. Both labels use the prior close only. Mean excess is the average daily excess on days in the bucket, times 252. That is an average rate, separate from a compounded return for the calendar period. The figure drops the bear low-vol bucket, which is 22 days.

| Bucket | Days | Avg QQQ weight | Rule mean excess | QQQ mean excess | Rule Sharpe | QQQ Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bull | 2,397 | 85% | 14.0% | 14.4% | 0.88 | 0.69 |
| Bear | 348 | 22% | -0.6% | 40.1% | -0.05 | 1.28 |
| Low vol | 843 | 98% | 10.2% | 12.9% | 0.77 | 0.96 |
| High vol | 1,902 | 68% | 13.0% | 19.8% | 0.79 | 0.78 |

Bear days here are days that follow a down year, so they include the rebound. The rule held 22% QQQ on those days and its mean excess was about zero, while QQQ's average excess on the same days was strongly positive. That is the cost of the filter on this test window.

Daily strategy excess on the test window, Newey-West standard errors, 8 lags (the rule of thumb 4 times (T/100) to the power 2/9). Alpha is annualized by multiplying the daily intercept by 252. The t-stat is the daily one.

| Regression | Alpha | t | QQQ beta | Other | R^2 |
| --- | ---: | ---: | ---: | --- | ---: |
| QQQ excess | 3.8% | 1.23 | 0.47 (t 8.11) | | 0.46 |
| QQQ plus momentum | 3.9% | 1.25 | 0.51 (t 7.22) | momentum 0.26 (t 3.05) | 0.48 |
| QQQ, IEF, momentum | 4.3% | 1.39 | 0.53 (t 8.25) | IEF 0.48 (t 5.46), momentum 0.31 (t 3.92) | 0.52 |

Momentum is a 12-month QQQ return that skips the most recent 21 sessions. The regressor is the excess return of being long QQQ when that signal is on and flat otherwise, minus QQQ excess. It is zero when the signal is long, and it is the market return that was avoided when the signal is flat. None of the alphas has a t-stat past 1.4. The return lines up with a partial QQQ beta, a bond sleeve, and a simple timing residual.

![Parameter grid, validation and test excess Sharpe](docs/figures/parameter_heatmap.png)

The marked cell is the validation winner. Test Sharpe on the grid stays in a tight band. That is the same fact as the 0.94 correlation.

### Execution

Next open: the signal is still the close. The position already held earns the gap from that close to the next open. The new weights are filled at the open, pay the one-way cost, and earn the open-to-close move. Adjusted open is the Yahoo raw open times the stored adjusted close, divided by the Yahoo raw close. Stored adjusted closes were not replaced. Missing opens on QQQ and IEF in the test window: 0.

| Fill | Rule CAGR | Rule Sharpe | Rule DD | QQQ CAGR | QQQ Sharpe | QQQ DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Next close (the study) | 14.2% | 0.78 | -24.7% | 19.0% | 0.79 | -35.1% |
| Next open | 13.3% | 0.73 | -25.5% | 19.0% | 0.78 | -35.1% |

Filling at the next open lowers the rule's Sharpe from 0.78 to 0.73. QQQ barely moves, because a buy-and-hold position trades once.

One-way cost, in bps, on the same test window. At 0 bps the rule's Sharpe is 0.794 and QQQ's is 0.786. At 2 bps, 0.790 against 0.786. At 5 bps, 0.784 against 0.785. At the study's 7 bps, 0.780 against 0.785. At 50 bps, 0.694 against 0.784. The rule's CAGR at 0 bps is 14.4%, against QQQ at 19.0%.

![Test excess Sharpe against one-way cost](docs/figures/cost_sensitivity.png)

![Regime excess Sharpe on the locked test](docs/figures/regime_sharpe.png)

### How the equity test is built

Data is Yahoo Finance adjusted close from the chart endpoint, cached as CSV under `data/prices/` (QQQ, SPY, IEF, BIL, and `^IRX` as `IRX.csv`). Adjusted close includes splits and dividends. The cash rate is the 13-week T-bill yield, lagged one session, divided by 100 and by 252. Gaps fall back to the lagged return of BIL. The locked-test panel runs from 1999-01-04 through 2026-12-08. The history study also uses `^NDX` from 1990-01-02, VFITX from 1991-10-28, and `^IRX` back to 1990-01-02.

`config/evaluation.toml` holds the split dates, the cost assumptions, and the grid. Those values were fixed before the test metrics were read.

Execution:

- A signal at the close of day t may use prices and returns through t only.
- The resulting weights earn the close-to-close return from t to t+1.
- Rebalance is every 5 trading days. Between rebalances, weights drift with returns.
- Turnover is half the sum of absolute weight changes, including cash, so a 100% rotation counts as 1.0 notional.
- Cash below zero pays the T-bill rate plus the borrow spread. Residual cash earns the T-bill rate.
- The entry cost is inside the first day's return, measured from a starting value of 1.

The regression predicts the next 5-session QQQ excess return (compounded price return minus compounded T-bill). Features, all known at the decision close, are trailing QQQ returns at 5, 21, 63, 126, and 252 sessions, distance to the 200-day average, 21-day and 63-day vol, their ratio, 21-day SPY and IEF returns, and the T-bill yield. Samples are non-overlapping and sit on the same 5-day grid as the trades, so a label ends on the next decision and does not overlap the next label. Training at a decision uses only samples whose label date is on or before that decision. Features are standardized with the training mean and standard deviation. Ridge does not penalize the intercept. The walk-forward book refits every 13 decisions. The frozen book is fit once on labels that end before the test and is not updated.

Baselines use the same dates, the same costs, and the same next-close fill: buy and hold QQQ, buy and hold SPY, 60/40 QQQ/IEF reset every rebalance, persistence (long QQQ for the next week if the last week's price return was positive, otherwise IEF), the mean of 50 random long-QQQ or long-IEF paths, and the vol target with the trend filter forced off.

## Crypto funding carry: locked test, 2023 to 2026

The carry book is long the spot coin and short the USD-M perpetual for the same dollar notional. The dashboard page is a different run. That page reads the short public OKX history. The numbers here are from `python -m src.carry`.

Binance's fapi and spot REST returned HTTP 451 from the environment that built the cache, and Bybit returned HTTP 403. The OKX public funding history answered, and paging it returned a window too short for a locked test. Deribit's public history answered for the inverse perpetual. That contract pays funding continuously, so it was not mixed into a linear book. The cache is Binance's public archive, `data.binance.vision`: USD-M funding, the spot 8-hour kline open, and the mark-price 8-hour open, for BTCUSDT and ETHUSDT. A missing mark bar is filled with the USD-M last-price open. The manifest records 36 such asset-bars. The panel is 7,578 contiguous 8-hour bars from 2020-01-01 00:00 UTC through 2026-11-30 16:00 UTC, stored in `data/carry/panel.csv`.

The signal needs 21 settled rates, so the first validation decision is 2020-01-07 16:00 UTC. Validation scores settlements through 2022-12-31 16:00 UTC. The test is 2023-01-01 00:00 UTC through 2026-11-30 16:00 UTC: 1,430 UTC days and 4,289 intervals. The entry hurdle and the asset set were chosen only on validation. The rule was maximum validation excess Sharpe, then a shallower validation drawdown, then fewer assets, then a higher hurdle. Lookback (21 settlements), the exit level (half the entry hurdle), the 5% hedge band, 10% initial margin, 5% maintenance, and the fee schedule were fixed in `config/carry.toml` and were not searched.

Spot notional is equity divided by 1.10, and the short posts 10% of perp notional as margin, so the coin and the margin together use the equity allocated to that asset. Posted margin earns nothing. Idle USDT earns the lagged 13-week T-bill (`^IRX`: the last print whose session date is strictly before the decision's UTC date, carried across weekends). Excess return subtracts that T-bill on the whole book, including capital posted as margin. A parallel move that leaves perp-wallet cash under 5% of perp notional is resized back to equal dollar notionals, and so is a hedge gap wider than 5%. Fees are the Binance VIP 0 taker schedule, 10 bps on spot and 5 bps on the perpetual, plus 1 bp of slippage on each leg. Spot maker on that schedule is also 10 bps, so the spot leg pays the same 10 bps. Slippage is an assumption for a small BTC or ETH order. It is an input, and the archive does not measure it.

Exchange default, auto-deleveraging, an insurance-fund shortfall, and a withdrawal halt sit outside this path. A venue failure can take the collateral. That risk is outside the Sharpe ratio.

Excess Sharpe is `mean(daily return - compounded lagged T-bill) / sample standard deviation of that excess * sqrt(365)`. A day compounds the 8-hour bars that settle on that UTC date. The interval is a circular block bootstrap with 21-day blocks, 2,000 draws, and the 2.5 and 97.5 percentiles. Cash earns the T-bill and nothing else, so its excess is zero and its interval is degenerate.

The validation winner is ETH only, with a 10% entry hurdle. Validation excess Sharpe was 6.50, validation CAGR 20.9%, validation max drawdown -4.7%. Mean funding in that window was 17.4% APR for BTC and 22.0% APR for ETH.

| Book | CAGR | Excess Sharpe | 95% interval | Max drawdown | Vol |
| --- | ---: | ---: | --- | ---: | ---: |
| Funding carry, ETH, 10% hurdle | 6.4% | 3.17 | 1.06 to 5.16 | -0.23% | 0.55% |
| Same book, fees set to zero | 7.2% | 5.71 | 4.23 to 7.17 | -0.15% | 0.44% |
| Same book, short fully funded | 5.1% | 1.53 | -0.67 to 3.54 | -0.13% | 0.32% |
| Cash at the T-bill | 4.6% | 0.00 | 0.00 to 0.00 | 0 | 0 |
| Buy and hold BTC | 38.3% | 0.85 | -0.22 to 1.92 | -53.6% | 44.4% |

Reading the table:

- After costs the carry compounded at 6.4% against 4.6% for T-bills. Total return over the test is 27.5% for the carry, 19.1% for cash, and 255.6% for BTC. The carry finished ahead of cash and far behind BTC on wealth.
- The carry's excess-Sharpe interval is 1.06 to 5.16 and excludes zero. BTC's interval is -0.22 to 1.92 and includes zero. Carry minus BTC on excess Sharpe is 2.32, with an interval of 0.02 to 4.61. The lower end is just above zero. That comparison is risk-adjusted. BTC's wealth path peaks on 2025-10-06 and troughs on 2026-11-21, a drawdown of -53.6%.
- The Sharpe is high because the variance is tiny. The book is in the market for 33.0% of test settlements. A day left in T-bills is a small positive day, which is why 95.9% of test days are up. Most of that hit rate is the cash rate.
- Fees remove 0.84 percentage points of CAGR (7.2% with zero cost, 6.4% with the taker schedule). Cumulative fees are 3.4% of starting capital. Cumulative funding credited is 17.1% of starting capital. Turnover, defined as half the sum of spot and perp notional traded, divided by average equity, is 4.46 times per year. No maintenance flatten fired.
- Fully funding the short (initial margin 100%, so each leg's notional is half of equity) cuts test CAGR to 5.1% and excess Sharpe to 1.53. The interval is -0.67 to 3.54 and includes zero. The cash comparison in this sample uses 10% margin on the perp.
- Across all 18 pre-specified configs, test excess Sharpe ran from -0.61 to 4.32. The 4.32 config was ETH with a 15% hurdle. It was not the validation winner. Holding both coins whenever trailing funding was positive (hurdle 0) had test CAGR 4.0% and excess Sharpe -0.61, which is below cash on a risk-adjusted basis. Mean settled funding in the test was 7.2% APR for BTC and 7.2% for ETH. 13.5% of BTC settlements and 14.3% of ETH settlements were negative. The validation Sharpe of 6.50 was a richer regime than the one the test delivered.

Negative funding inside the test is small. ETH's worst run is 2026-04-23 08:00 UTC to 2026-04-28 08:00 UTC, 16 settlements, sum of rates -0.000975. Over those timestamps the carry's equity moved with cash, so the selected book was flat and did not pay that spell. The worst single ETH print in the test is -0.000365 on 2026-02-23 08:00 UTC. The strategy's own worst drawdown is -0.23%, from the 2026-08-26 00:00 UTC peak to the 2026-09-01 16:00 UTC trough. Cash returned +0.068% between those same two timestamps. The largest absolute basis in the test is 0.49% for BTC and 0.39% for ETH, both at 2023-07-31 00:00 UTC.

The worst funding in the archive is in the validation window that chose the hurdle. BTC's worst run is 2020-03-12 16:00 UTC to 2020-03-20 08:00 UTC, 24 settlements, sum of rates -0.0104, and the print on 2020-03-13 08:00 UTC is -0.30%. That week is the March 2020 crash. ETH's worst single print is -0.356% on 2021-05-19 16:00 UTC. ETH's worst run is 2022-09-08 08:00 UTC to 2022-09-16 08:00 UTC, 25 settlements, sum of rates -0.0135, the week of the Ethereum merge. A test that starts in 2023 does not include those spells.

A block of 21 days can be shorter than a funding regime, so the interval can be too narrow. The drop from a 6.50 validation Sharpe to 3.17 on the test is the clearer warning. Choosing among 18 configs still peeks at the validation window. The 0.23% test drawdown is the worst peak-to-trough on this path. It is not a bound on how much the trade can lose. The 2020 and 2021 prints show a single settlement can cost 0.3% of notional, and those prints were visible when the hurdle was chosen.

![Locked test equity versus cash and BTC](docs/figures/carry_test_equity.png)

![Locked test drawdowns](docs/figures/carry_test_drawdown.png)

![Locked test excess Sharpe with block bootstrap intervals](docs/figures/carry_test_sharpe.png)

![Settled funding APR in the locked test](docs/figures/carry_test_funding.png)

## Limitations

- On the locked QQQ test, the Sharpe gap versus QQQ is -0.005 (interval -0.35 to 0.31), the CAGR gap is -4.9 percentage points (interval -13.2 to +2.4), and the drawdown gap is +10.4 percentage points (interval -3.5 to +24.0). All three include zero. From 2000 the CAGR and Sharpe gaps versus QQQ also include zero. The drawdown gap in that longer window stays positive in the bootstrap, and the point estimate sits on the edge of the interval because resamples do not rebuild the -83% crash.
- The 27 QQQ configs have average correlation 0.94. The deflated Sharpe ratio on the validation window is 0.946 against a hurdle of 0.21, because the Sharpes hardly differ. PBO is 0.373. Hansen's SPA p-value is 1 on the validation window and on the test: every config had a lower average return than QQQ. The drop from a 1.02 validation Sharpe to 0.78 on the test is the selection cost.
- QQQ, SPY, and IEF are today's tickers. That is mild survivorship bias. VFITX is a mutual fund with one daily NAV, and the 1992 to 1999 selection uses the Nasdaq-100 price index, so that Sharpe omits dividends.
- A next-open fill lowers the test Sharpe from 0.78 to 0.73. Seven bps one way is an assumed cost. At zero cost the rule's Sharpe is 0.794 against QQQ's 0.786, and its CAGR is 14.4% against 19.0%.
- Daily alpha versus QQQ has a t-stat of 1.23. Adding IEF and a 12-month timing residual leaves the t-stat at 1.39. The block length of 21 was set in advance. Regime labels are descriptive: bear means the prior year was down, and on this test those days include the rebound the filter sat out.
- The ridge model has MAE 0.02160. A forecast of zero has MAE 0.02142. The coefficient chart records that fit.
- Price-blind Claude has a higher Brier than the market and a higher Brier than a coin flip on these 278 contracts. The differences are large enough that the cluster intervals exclude zero. The production prompt shows the price and tells the model to anchor on it, and that arm is also higher than the market (Brier difference +0.021, cluster interval +0.002 to +0.039). The self-consistency spread has a correlation of -0.018 with squared error, and that interval includes zero. The price-blind pool versus a market-only logistic is -0.001, and that interval includes zero too.
- Weather is 53 of 278 contracts, and contracts that share a resolution date are dependent. The intervals resample (resolution date, category) clusters, 167 of them, so same-day weather markets move together in the bootstrap. A 0.005 Brier edge is still out of reach: the power calculation wants several thousand contracts for the app prompt and tens of thousands for the price-blind prompt.
- Thirty Kelly trades is a small sample. That book finished at 0.929, below the starting bankroll of 1.00, with a worst drawdown of 0.331. The logistic and coin-flip books on the same chart finished lower.
- Google News RSS is a stand-in for the live Reuters and BBC feeds, which cannot be rewound. 1,568 relevant headlines were dropped because they were timestamped after the forecast. 33 contracts had no headline left. The question-text check is a phrase list. It found no asserted outcomes, and it can miss a hint that is not on the list.
- Polymarket rows use an assumed 1 cent half-spread because the history endpoint returns trades. Kalshi fees use the July 2026 taker schedule, multiplier 0.07. Polymarket rows in this cache use a fee multiplier of 0 and pay the assumed spread instead.
- The in-app Brier score, once paper trades close, still infers the outcome from the sign of PnL rather than from the exchange settlement. The resolved-contract study uses the settlement.
- The metrics page reports closed-trade PnL mean over its standard deviation as "PnL mean/std". That card is a ratio of closed-trade PnL, and it is separate from an annualized return Sharpe.
- Live paper rebalance uses the previous session's signal and the latest close, which matches the study's lag. Its financing series is lagged BIL. The locked study uses lagged `^IRX`. The live crypto book uses the short OKX history. The locked carry test uses the Binance archive.
- The carry Sharpe of 3.17 comes with 0.55% volatility and a 0.23% test drawdown. Fully funding the short drops the excess Sharpe to 1.53, and that interval includes zero. The path omits exchange default. The 2020 and 2021 funding prints, which sit in the validation window, show a single settlement can cost about 0.3% of notional.
- This is research code. It is not a trading system and it is not advice.

## Layout

```
src/main.py             FastAPI app
src/scheduler.py        paper-trading jobs
src/prediction/         LLM probability, shrinkage, edge after the spread
src/risk/               fractional Kelly and account limits, including the STOP file
src/paper_trading/      prediction-market paper fills and scorekeeping
src/markets/            locked contract study, CLI is python -m src.markets
src/evaluation/         locked ETF study, CLI is python -m src.evaluation
src/quant/              QQQ paper book and dashboard backtest
src/carry/              locked funding-carry study, CLI is python -m src.carry
src/crypto/             funding-carry paper book, short OKX history
config/evaluation.toml
config/carry.toml
config/markets.toml
data/prices/            cached adjusted closes used by the ETF study
data/carry/             cached 8h funding, spot, and perp prices
data/markets/           resolved contracts, pre-resolution prices, and cached Claude outputs
docs/figures/           charts committed from the studies
docs/results.json       ETF metrics, grid, and curves
docs/carry_results.json funding-carry metrics, grid, and curves
docs/market_results.json resolved-contract metrics
```
