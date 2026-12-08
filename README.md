# Market Prediction Bot

Paper-trading research code. Nothing here sends an order.

The repository has two parts, and they should not be confused.

The FastAPI app scans Kalshi and Polymarket, drafts research from RSS and ESPN, asks an LLM for a probability, sizes a paper trade with fractional Kelly, and keeps a dashboard. Claude was not called in the resolved-contract study below, because there is no API key here, so that study does not measure the LLM. The dashboard is still not evidence that Claude beats the market.

The part that is measured is a locked study of liquid ETFs. It asks whether a pre-registered trend and volatility rule, or a weekly ridge regression, beats simple baselines on QQQ after costs on data that was not used to choose parameters. It does not.

## Result

Test window: the first return is 2016-01-08 and the last is 2026-12-08 (2,745 trading days). The position for each day is chosen at the previous close. Costs are 5 bps commission plus 2 bps slippage on one-way turnover. Borrowing above 100% gross pays the lagged T-bill rate plus 1% a year. The selected rule does not use leverage.

Parameters were chosen only on the validation window (returns ending 2016-01-07). The selection rule was maximum validation excess Sharpe, then a shallower validation drawdown, then a lower leverage cap, then a lower vol target, then a shorter moving average. The winner was a 200-day average, a 20% vol target, and a 1.0 leverage cap. Its validation excess Sharpe was 1.02. On the test it is 0.78.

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

What this says:

- The selected rule does not beat buy-and-hold QQQ on CAGR (14.2% vs 19.0%) or on excess Sharpe (0.78 vs 0.79). It does cut the worst drawdown (-24.7% vs -35.1%).
- Against SPY it is close on CAGR (14.2% vs 14.7%), a bit higher on Sharpe (0.78 vs 0.73), and shallower on drawdown.
- Switching the trend filter off, with the same vol target and cap, beat the selected rule on the test (16.8% CAGR, 0.84 Sharpe) and still trailed QQQ on CAGR. That variant was not eligible for selection. It is an ablation, reported because hiding it would overstate the filter.
- Across all 27 pre-specified configs, test CAGR stayed below QQQ. The best test CAGR in the grid was 18.2%. Test excess Sharpe ranged from 0.57 to 0.82. The 0.82 config was not the validation winner.
- Costs on the selected rule remove about 0.25 percentage points of CAGR (14.40% with zero cost, 14.15% with costs). One-way turnover is about 3.1 times equity per year.
- Persistence and random both lose to holding the index and to cash-like mixes.
- The weekly ridge model does not beat predicting zero. On 549 test weeks, MAE is 0.02160 versus 0.02142 for a forecast of 0. RMSE is 0.0290. Correlation with realized excess is -0.04. Directional accuracy is 51.5%, against 51.2% for persistence. Trading the sign (QQQ if the prediction is positive, otherwise IEF) earns 9.1% CAGR and 0.45 excess Sharpe, below QQQ, SPY, and the trend rule. Alpha was 10, chosen by validation RMSE, not by test PnL.

Figures below are the files written by `python -m src.evaluation`. The same numbers are in `docs/results.json`.

![Test equity curves versus baselines](docs/figures/test_equity_curves.png)

![Test drawdowns](docs/figures/test_drawdowns.png)

![Test excess Sharpe](docs/figures/test_excess_sharpe.png)

![Predicted versus realized weekly excess, and the error histogram](docs/figures/prediction_error.png)

![Mean absolute ridge coefficient by feature](docs/figures/feature_importance.png)

The prediction scatter is the point of the model section. Forecasts sit near zero while realized weekly excess moves several percent. The coefficient chart is the same fact in another form: after standardization, slopes are a few tenths of a percent. Green bars are a positive mean coefficient across test-window refits. Red bars are negative. They are not a claim that those features forecast returns.

## Resolved contracts

The ETF study does not say whether the prediction-market bot is any good. This section is that question, with one hard limit: the bot's probability is a call to `claude-sonnet-4-6`, and this environment has no `ANTHROPIC_API_KEY`. No Claude call was made, and no model output was invented or cached. The numbers below are not a Claude-versus-market result.

What was scored, from public Kalshi and Polymarket data cached in `data/markets/resolved.json`:

- 96 resolved binary contracts. 58 are Kalshi and 38 are Polymarket. Resolutions run from 2025-08-01 through 2026-12-07.
- The forecast time is 24 hours before resolution. The price is the last quote at or before that time, and it has to be less than 48 hours old. Prints after the forecast time are ignored.
- Contracts are kept only when that price is between 0.05 and 0.95 and volume is at least 500. One contract is kept per event, the highest-volume one, and at most 40 per category.
- Kalshi prices are the bid/ask midpoint when the spread is at most 10 cents, otherwise the last trade with a 1 cent half-spread assumed around it. Polymarket's history endpoint returns trades, not a book, so every Polymarket row uses that same 1 cent half-spread. The source of each row is in the cache.
- Anthropic lists a reliable knowledge cutoff of August 2025 for `claude-sonnet-4-6` and a training-data cutoff of January 2026. Of the 96 contracts, 14 resolved from 2025-08-01 through 2026-01-31, inside that training window, and 82 resolved from 2026-02-06 through 2026-12-07, after it. The headline table uses the 82. The 14 are used only as earlier training rows for the logistic model. Because Claude was not called, the cutoff does not change any probability in this section. It would be the split to use if a key is added later.

On those 82 contracts the market price is a better probability than 50 percent.

| Forecast | Contracts | Brier | Log loss |
| --- | ---: | ---: | ---: |
| Market price, 24 hours before resolution | 82 | 0.199 | 0.578 |
| Constant 50 percent | 82 | 0.250 | 0.693 |

Market Brier minus coin Brier is -0.051. A paired bootstrap with 2,000 resamples has a 95 percent interval of -0.093 to -0.006. The interval is entirely below zero, so the market beats a coin on this sample. Murphy's decomposition of the market, in 10 bins, is uncertainty 0.243, resolution 0.068, reliability 0.017.

Categories in the 82: weather 37, other 17, politics 11, sports 8, macro 7, breaking news 2. Sources: Kalshi 58, Polymarket 24. Weather is daily city-temperature contracts, and several sports rows are different games in the same week. The bootstrap treats every contract as independent, so the interval is narrower than a cluster bootstrap would be.

A walk-forward logistic regression is included because it can be run with no API key. It is not the bot. At each contract it is fit only on contracts that had already resolved, using the logit of the price, log volume, and category. The penalty is fixed at 1. It does not beat the market. On the 56 post-cutoff contracts with at least 40 earlier resolutions, its Brier is 0.231 against the market's 0.196 on the same rows. The difference, model minus market, is +0.035, with a 95 percent interval of -0.010 to +0.076. Log loss is 0.655 against the market's 0.573. The interval includes zero and the point estimate is worse than the market.

The bot's sizing rule was then applied to that logistic probability, not to a Claude probability. With no track record the trust weight starts at 0.35 times a confidence factor of 0.75, so the probability that is allowed to bet is pulled most of the way back to the market. Mean trust on the 56 was 0.28, and the shrunk probabilities have Brier 0.196, the same as the market to three digits. Quarter Kelly, a 4 percent minimum edge, and a 5 percent position cap, charged at the ask and with Kalshi's July 2026 taker fee `round up(0.07 * contracts * price * (1 - price))`, still placed 29 trades. Six won. The paper bankroll finished at 0.89, a loss of 10.7 percent, with a worst drawdown of -34.9 percent. The same rules with a probability of 0.5 finished at 0.86 after 50 trades. Not trading, which is what "trust the market" means when your probability equals the price, stays at 1.00. On this sample the sizing rule did not add value over doing nothing.

![Reliability of the market price and the walk-forward logistic](docs/figures/market_calibration.png)

![Brier differences with paired bootstrap intervals](docs/figures/market_brier_difference.png)

![Paper bankroll for the shrunk logistic, a coin-flip belief, and no trading](docs/figures/market_kelly_pnl.png)

```bash
python -m src.markets
python -m src.markets --refresh
```

The first command scores the cached contracts and rewrites `docs/market_results.json` and the three figures. `--refresh` downloads from Kalshi and Polymarket again. Research items passed to a future LLM call have to carry a `published` timestamp at or before the forecast time. Undated items and anything later are dropped. That filter is tested. It was not used to build a brief here, because there was no model call to attach a brief to.

## How the test is built

Data is Yahoo Finance adjusted close from the chart endpoint, cached as CSV under `data/prices/` (QQQ, SPY, IEF, BIL, and `^IRX` as `IRX.csv`). Adjusted close includes splits and dividends. The cash rate is the 13-week T-bill yield, lagged one session, divided by 100 and by 252. Gaps fall back to the lagged return of BIL. The download used for the numbers above runs from 1999-01-04 through 2026-12-08.

`config/evaluation.toml` holds the split dates, the cost assumptions, and the grid. Those values were fixed before the test metrics were read.

Execution:

- A signal at the close of day t may use prices and returns through t only.
- The resulting weights earn the close-to-close return from t to t+1.
- Rebalance is every 5 trading days. Between rebalances, weights drift with returns.
- Turnover is half the sum of absolute weight changes, including cash, so a 100% rotation counts as 1.0 notional.
- Cash below zero pays the T-bill rate plus the borrow spread. Residual cash earns the T-bill rate.
- The entry cost is inside the first day's return, measured from a starting value of 1.

The trend rule, when the index is above its moving average, holds `min(cap, vol_target / realized_vol)` in QQQ and puts any uninvested remainder in IEF. Below the average it holds IEF. Realized vol is the sample standard deviation of the last 21 daily returns, annualized. If IEF is not yet listed, the remainder is cash.

The regression predicts the next 5-session QQQ excess return (compounded price return minus compounded T-bill). Features, all known at the decision close, are trailing QQQ returns at 5, 21, 63, 126, and 252 sessions, distance to the 200-day average, 21-day and 63-day vol, their ratio, 21-day SPY and IEF returns, and the T-bill yield. Samples are non-overlapping and sit on the same 5-day grid as the trades, so a label ends on the next decision and does not overlap the next label. Training at a decision uses only samples whose label date is on or before that decision. Features are standardized with the training mean and standard deviation. Ridge does not penalize the intercept. The walk-forward book refits every 13 decisions. The frozen book is fit once on labels that end before the test and is not updated.

Baselines use the same dates, the same costs, and the same next-close fill:

- Buy and hold QQQ, and buy and hold SPY, entered once.
- 60/40 QQQ/IEF, reset every rebalance.
- Persistence: long QQQ for the next week if the last week's price return was positive, otherwise IEF.
- Random: each rebalance is long QQQ or IEF with equal probability. The table reports the mean of 50 seeds. Seed 0 is also stored in `docs/results.json`.
- Vol target with the trend filter forced off, using the selected vol target and cap.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.evaluation
```

That command reads `data/prices/`, writes `docs/figures/*.png`, and overwrites `docs/results.json`. It does not use the network.

```bash
python -m src.evaluation --refresh
```

Redownloads adjusted closes from Yahoo's chart endpoint. If that call fails, the loader tries Stooq. A Stooq file is an unadjusted close, and the manifest in `data/prices/manifest.json` records which source each ticker used. The committed files are Yahoo adjusted closes.

Tests, lint, and types:

```bash
pip install -r requirements-dev.txt
ruff format --check src tests
ruff check src tests
mypy
pytest
```

GitHub Actions runs those four commands on Python 3.12.

## App

The web app is a separate paper account. It is not the study above.

```bash
cp .env.example .env
python -m src.main
```

Open `http://127.0.0.1:8000` and sign in with `ADMIN_EMAIL` / `ADMIN_PASSWORD`. A `STOP` file in the repo root blocks new prediction-market trades until it is removed.

| Variable | Role |
| --- | --- |
| `SECRET_KEY` | Signs the session cookie. The sample value is a placeholder. |
| `DATABASE_URL` | Postgres URL. Empty uses SQLite at `data/bot.db`. |
| `ANTHROPIC_API_KEY` | LLM calls. Empty skips probability estimates. |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | First-boot admin, if the user table is empty. |
| `KALSHI_API_KEY`, `KALSHI_API_SECRET`, `POLYMARKET_API_KEY` | Optional. Scanners fall back when they are empty. |

No live API key is stored in the repo. `.env.example` contains placeholders only.

The quant page can rerun a backtest of whatever parameters are saved in settings. That run uses the same next-close engine as the study, with the saved cost and a lagged BIL cash rate (or 1% a year before BIL exists). It is not the locked test unless the saved parameters match the validation pick and you still prefer `python -m src.evaluation` for the table above. Default settings are the validation pick: 20% vol target, 1.0 cap, 200-day average, 21-day vol, 5 bps plus 2 bps slippage.

The crypto page paper-trades a funding-rate carry using public OKX history. The signal uses trailing funding only, and fees are charged on turnover. The history the exchange returns is short. This README does not quote an annualized Sharpe from it.

Layout:

```
src/evaluation/     locked study, CLI is python -m src.evaluation
src/quant/          paper book and dashboard backtest, same signal function
src/crypto/         funding-carry paper book
src/prediction/     LLM probability, shrinkage, edge after the spread
src/risk/           fractional Kelly and account limits
src/paper_trading/  prediction-market paper fills and scorekeeping
config/evaluation.toml
data/prices/        cached adjusted closes used by the ETF study
data/markets/       cached resolved contracts and pre-resolution prices
docs/figures/       charts committed from both studies
docs/results.json   ETF metrics, grid, and curves
docs/market_results.json  resolved-contract metrics
```

## Limitations

- The test window is mostly a bull market. A rule that lags QQQ and loses less in the 2022 drawdown is a risk cut, not evidence of alpha. The 2008 crash is not in the test. It is also a poor training ground for this universe because IEF lists in 2002 and the feature set needs a long warmup.
- Choosing among 27 configs on four years of validation still peeks at that window. The drop from 1.02 validation Sharpe to 0.78 test Sharpe is the visible cost. The grid's best test Sharpe was not the one that won validation, which is why the rule was frozen before the test was scored.
- QQQ, SPY, and IEF are today's tickers. That is mild survivorship bias for this particular set, and it is still bias.
- Fills are the next close, not the next open, and 7 bps round-trip-per-unit is an assumption for liquid ETFs, not a measured spread or market-impact model.
- The ridge model has no edge against a forecast of zero. Publishing its coefficients is documentation of a negative result, not a feature-importance discovery.
- Claude was not scored. There is no `ANTHROPIC_API_KEY` in this environment, so `src/prediction/probability_estimator.py` was not called and no forecast cache was written. The resolved-contract section answers a narrower question: the market versus 50 percent, and a leakage-safe logistic regression that is not the bot. Adding a key and caching Claude's outputs, with articles dated before the forecast, is the missing piece.
- The resolved-contract bootstrap treats contracts as independent. Weather days and games in the same week are not. The interval is too narrow for that reason. Weather is 37 of the 82 post-cutoff contracts.
- Polymarket rows use an assumed 1 cent half-spread because the history endpoint returns trades. Kalshi fees use the July 2026 taker schedule, multiplier 0.07, including on Polymarket rows only when their stored multiplier is that value. Polymarket rows in this cache use a fee multiplier of 0 and pay the assumed spread instead.
- The prediction-market bot's in-app Brier score, once paper trades close, still infers the outcome from the sign of PnL rather than from the exchange settlement. The resolved-contract study uses the settlement.
- The prediction-market metrics page used to call mean closed-trade PnL over its standard deviation a Sharpe ratio. The card is now "PnL mean/std". It is not an annualized return Sharpe.
- Live paper rebalance uses the previous session's signal and the latest close, which matches the study's lag. Its financing series is not identical to the study's lagged `^IRX` series.
- This is not a trading system and it is not advice.
