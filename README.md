# Market Prediction Bot

Paper-trading research code. Nothing here sends an order.

The repository has two parts, and they should not be confused.

The FastAPI app scans Kalshi and Polymarket, drafts research from RSS and ESPN, asks Claude for a probability, sizes a paper trade with fractional Kelly, and keeps a dashboard. The resolved-contract section below is that Claude call, scored on contracts that settled after the model's training-data cutoff.

The part that is measured is a locked study of liquid ETFs. It asks whether a pre-registered trend and volatility rule, or a weekly ridge regression, beats simple baselines on QQQ after costs on data that was not used to choose parameters. On the locked test that starts in 2016, it does not: the gaps versus QQQ are inside the bootstrap noise. A longer window that includes 2000 to 2002 and 2008 is below. There the same rule cuts the drawdown, and the CAGR and Sharpe gaps versus QQQ still have intervals that include zero.

The funding-rate carry has its own locked study further down. It is a separate book from the ETF test.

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

The sections below are the checks a skeptic would ask for. They use the same locked rule and the same 27 configs. They do not pick a new winner from the test window.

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

A positive drawdown gap means the rule's loss from its peak was smaller. All three intervals include zero. On this window the point estimates are not distinguishable from QQQ.

![Bootstrap intervals for test excess Sharpe](docs/figures/sharpe_intervals.png)

### Multiple testing across the 27 configs

The validation window is 1,010 days, ending 2016-01-07. That is where the winner was chosen. Average pairwise correlation of the 27 excess-return streams is 0.94, so these are not 27 independent strategies.

Deflated Sharpe ratio, Bailey and Lopez de Prado. The Sharpe inside the formula is the non-annualized excess Sharpe (mean over standard deviation with divisor T, not T-1). Skewness and kurtosis are the raw moments of that excess. The hurdle is the expected maximum Sharpe under a null of zero skill, using N=27 and the cross-sectional variance of the 27 validation Sharpes. Annualized figures below are the per-day Sharpe times sqrt(252), so they line up with the table.

| | |
| --- | ---: |
| Validation Sharpe, annualized | 1.02 |
| Hurdle Sharpe, annualized | 0.21 |
| Variance of the 27 annualized Sharpes | 0.010 |
| Skewness | -0.33 |
| Kurtosis | 4.62 |
| Deflated Sharpe ratio | 0.946 |
| Probabilistic Sharpe versus zero, same window | 0.978 |

0.946 is the estimated probability that the true validation Sharpe exceeds zero after that hurdle. It is just short of 0.95. The hurdle is low because the 27 Sharpes barely differ. Treating them as independent experiments with a wide Sharpe dispersion would deflate more. This calculation does not. It also does not compare the rule to QQQ.

On the test window the same probability versus zero is 0.994, and versus the validation hurdle it is 0.969. A long equity book in this sample will clear zero. The comparison that matters is the paired interval above.

Probability of backtest overfitting, combinatorially symmetric cross-validation on the 27 validation excess-return streams. 16 contiguous slices, all 12,870 choices of 8 slices as the in-sample half. For each split the in-sample Sharpe winner's out-of-sample rank is scored as a mid-rank between 0 and 1. PBO is the fraction of splits where that rank is below one half.

PBO is 0.373. Mean logit of the rank is 0.32. The usual worry line is 0.5. This search does not cross it. The splits are rearrangements of the validation window, not the locked test.

Hansen's SPA test, and the conservative full-recentered version that plays the role of a studentized White reality check. The loss differential is each config's daily return minus QQQ. The statistic is the maximum studentized mean, floored at zero. Critical values are a stationary bootstrap with the same block length and 2,000 draws. The long-run variance is the one implied by that bootstrap.

On the validation window the best config's average return was 0.2 percentage points a year below QQQ, so the statistic is 0 and every p-value is 1. On the test window the best of the 27 was 1.2 percentage points a year below QQQ. The statistic is again 0 and the consistent and upper p-values are 1. No config beat buy-and-hold QQQ on average return, in the search window or on the locked test. SPA is a test of mean return, not of Sharpe.

### History that includes 2000 to 2002 and 2008

QQQ is listed from 10 March 1999, so both crashes are on QQQ itself. IEF is not listed until 30 July 2002. Before that, the defensive sleeve is VFITX (Vanguard Intermediate-Term Treasury Investor shares, adjusted close, dividends reinvested), and cash only if VFITX is not tradable yet. On any day IEF is tradable, the sleeve is IEF. The signal still uses only QQQ. VFITX is a mutual fund with one NAV a day, not an ETF open.

Two uses of that history:

The frozen rule is the validation winner (200-day average, 20% vol target, cap 1.0) run from the first valid signal, 2000-01-07, through 2026-12-08 (6,770 days). Years before 2012 were not used to choose it. That is a backward holdout, not a prospective test: the rule was chosen later, with knowledge that those crashes had happened.

The proxy lock chooses among the same 27 configs on ^NDX and VFITX from 1992-01-02 through 1999-12-31, with the same rank rule, then trades QQQ from 2000-01-07. ^NDX is a price index, so that selection Sharpe omits dividends. The cash rate is lagged ^IRX, which is carried back to 1990-01-02 for this window only. The winner was again a 200-day average, a 20% vol target, and a cap of 1.0. Selection excess Sharpe was 0.90, CAGR 21.5%, max drawdown -18.4%. Because the winner matches the validation rule, the QQQ path from 2000 is the frozen path. It is not a second, different result.

| | CAGR | Excess Sharpe | Max drawdown |
| --- | ---: | ---: | ---: |
| Frozen rule, 2000-01-07 to 2026-12-08 | 11.1% | 0.66 | -24.7% |
| Buy and hold QQQ | 8.8% | 0.38 | -83.0% |
| Buy and hold SPY | 8.2% | 0.41 | -55.2% |

Paired bootstrap versus QQQ, same block and 2,000 draws: Sharpe +0.284 (from -0.058 to +0.615), CAGR +2.4 percentage points (from -6.2 to +10.7). Both include zero. The drawdown gap is +58.3 percentage points. The bootstrap interval for that gap runs from +9.2 to +57.9 and the point estimate sits just above it. Resamples seldom rebuild the one crash that took QQQ down 83%, so the size of the gap is not well measured. The interval stays positive.

Subperiods are scored on their own daily returns. Drawdown is from the peak inside the window, not from a peak that fell in an earlier window. The 2016 to 2026 row is a slice of the continuous book (2,749 days). It is not the locked test (2,745 days, a fresh entry). That is why 13.5% and 0.74 are not the 14.2% and 0.78 in the table at the top.

| Window | Role for the frozen rule | Rule CAGR | Rule Sharpe | Rule DD | QQQ CAGR | QQQ Sharpe | QQQ DD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2000-2002 | prior holdout | 6.5% | 0.30 | -17.2% | -33.0% | -0.59 | -83.0% |
| 2003-2006 | prior holdout | 7.9% | 0.43 | -13.6% | 15.9% | 0.76 | -17.3% |
| 2007-2009 | prior holdout | 13.6% | 0.79 | -15.3% | 2.4% | 0.16 | -53.4% |
| 2010-2011 | prior holdout | -0.6% | 0.04 | -17.2% | 11.5% | 0.61 | -16.1% |
| 2012-2015 | selection window | 16.2% | 1.15 | -14.2% | 20.5% | 1.32 | -13.9% |
| 2016-2026 | after selection | 13.5% | 0.74 | -24.7% | 18.3% | 0.76 | -35.1% |

The rule was positive in 2000 to 2002 while QQQ compounded at -33.0%, and in 2007 to 2009 it made 13.6% with a -15.3% drawdown against QQQ's -53.4%. It gave that back in the rebounds, including 2010 to 2011.

Walk-forward uses only QQQ, IEF, and VFITX before IEF, and re-selects before each block. Blocks start in January 2004, 2008, 2012, 2016, 2020, and 2024. Selection uses every day from the first valid signal up to the day before the block, and the book is not restarted at the boundary. Stitched out-of-sample length is 5,770 days.

| | CAGR | Excess Sharpe | Max drawdown |
| --- | ---: | ---: | ---: |
| Walk-forward | 8.5% | 0.66 | -22.2% |
| QQQ over the same days | 14.3% | 0.64 | -53.4% |

Sharpe gap +0.013 (from -0.311 to +0.359). CAGR gap -5.8 percentage points (from -12.9 to +1.5). Drawdown gap +31.2 percentage points (from +6.8 to +44.1). The shallower drawdown is the one gap whose interval excludes zero. The search keeps the 200-day average and drops the vol target to 10%. That is not the validation winner.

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

A day is bull if the prior 252-day QQQ price return was positive, and bear if it was negative. High vol means the prior 21-day realized vol was at or above the median of that same series on the validation window, which is 13.7%. Both labels use the prior close only. Mean excess is the average daily excess on days in the bucket, times 252. It is not a compounded return for the calendar period. The figure drops the bear low-vol bucket, which is 22 days.

| Bucket | Days | Avg QQQ weight | Rule mean excess | QQQ mean excess | Rule Sharpe | QQQ Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bull | 2,397 | 85% | 14.0% | 14.4% | 0.88 | 0.69 |
| Bear | 348 | 22% | -0.6% | 40.1% | -0.05 | 1.28 |
| Low vol | 843 | 98% | 10.2% | 12.9% | 0.77 | 0.96 |
| High vol | 1,902 | 68% | 13.0% | 19.8% | 0.79 | 0.78 |

Bear days here are days that follow a down year, so they include the rebound. The rule held 22% QQQ on those days and earned about zero, while QQQ's average excess on the same days was strongly positive. That is the cost of the filter on this test window, not a claim that the rule made money in a falling market.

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

Filling at the next open makes the rule worse, not better. QQQ barely moves, because a buy-and-hold position trades once.

One-way cost, in bps, on the same test window. At 0 bps the rule's Sharpe is 0.794 and QQQ's is 0.786. At 2 bps, 0.790 against 0.786. At 5 bps, 0.784 against 0.786. At the study's 7 bps, 0.780 against 0.785. At 50 bps, 0.694 against 0.784. The rule's CAGR at 0 bps is 14.4%, against QQQ at 19.0%. CAGR never crosses.

![Test excess Sharpe against one-way cost](docs/figures/cost_sensitivity.png)

![Regime excess Sharpe on the locked test](docs/figures/regime_sharpe.png)

## Resolved contracts

The bot's probability is one call to `claude-sonnet-4-6`, the model in `config/markets.toml` and the app default. All 82 contracts that resolved after the January 2026 training-data cutoff were scored. Each prompt is the same template the app uses (`prompts/probability_estimation_prompt.md`), filled with the question, the yes price at the forecast time, and a brief. Outputs and a SHA-256 of each prompt are in `data/markets/llm_forecasts.json`. Rescoring does not call the API.

Live RSS feeds cannot be rewound, so the brief is not a replay of the app's Reuters and BBC feeds. For each contract a Google News RSS query is limited to the 14 days before the forecast, and `published_before` drops anything dated after the forecast time or missing a date. That is the same filter the tests cover. 77 contracts had at least one dated article. 5 had none, and those prompts contain only the question and the price, plus the app's "no articles" brief. No ESPN scoreboard was used. A live scoreboard would be the score after the game, which is leakage.

The other sample rules are unchanged. 96 contracts are cached, 58 Kalshi and 38 Polymarket, from 2025-08-01 through 2026-12-07. The price is the last quote at or before 24 hours before resolution, no older than 48 hours, between 0.05 and 0.95, volume at least 500, one contract per event. Anthropic's reliable knowledge cutoff for this model is August 2025, and the training-data cutoff is January 2026. 14 cached contracts fall inside that window and were not sent to Claude. The 82 that were sent resolved from 2026-02-06 through 2026-12-07. Categories: weather 37, other 17, politics 11, sports 8, macro 7, breaking news 2. Sources: Kalshi 58, Polymarket 24.

| Forecast | Contracts | Brier | Log loss |
| --- | ---: | ---: | ---: |
| Claude raw | 82 | 0.195 | 0.571 |
| Market price, 24 hours before resolution | 82 | 0.199 | 0.578 |
| Constant 50 percent | 82 | 0.250 | 0.693 |
| Claude shrunk toward the market | 82 | 0.197 | |

Claude minus market Brier is -0.0036. A paired bootstrap of 2,000 resamples has a 95 percent interval of -0.021 to +0.009. The interval includes zero. The point estimate is a small improvement, and this sample does not show that Claude beats the market. Market minus coin is -0.051, interval -0.093 to -0.006, so the market does beat 50 percent. Claude's 10-bin decomposition is uncertainty 0.243, resolution 0.071, reliability 0.017.

Weather is 37 of the 82. Those city-temperature contracts are correlated across days, and some sports rows sit in the same week. The bootstrap treats every contract as independent, so the interval is narrower than a cluster bootstrap would be.

The blend uses the bot's trust rule. Base trust is 0.35, max trust is 0.85, and the sample constant is 20. Trust for a category uses only Claude forecasts whose contracts had already resolved, and Claude's own confidence. Mean confidence was 0.27 and mean trust was 0.26, so the betting probability stays close to the market. That is why the shrunk Brier is 0.197.

Quarter Kelly, a 4 percent minimum edge, and a 5 percent position cap, charged at the ask, then placed 2 trades. One won. The paper bankroll finished at 1.13, with a worst drawdown of -3.2 percent. Two trades is not evidence of an edge. Kalshi rows pay the July 2026 taker fee `round up(0.07 * contracts * price * (1 - price))`. Polymarket rows pay no fee in this cache and an assumed 1 cent half-spread, because the history endpoint returns trades. The same rules on the earlier logistic signal still finish at 0.89 after 29 trades, and a probability of 0.5 finishes at 0.86 after 50 trades. Not trading stays at 1.00.

The API log for the 82 successful calls is 48,789 input tokens and 27,134 output tokens. At the published Sonnet 4.6 rates of $3 and $15 per million, that is about $0.55. No retry was needed. An earlier pass of 82 attempts failed in the local database before any HTTP request and was not billed. The cache field `api_calls` counts both.

![Reliability of Claude, the market price, and the logistic](docs/figures/market_calibration.png)

![Brier differences with paired bootstrap intervals](docs/figures/market_brier_difference.png)

![Paper bankroll after fees and the spread](docs/figures/market_kelly_pnl.png)

```bash
python -m src.markets
python -m src.markets --refresh
python -m src.markets --claude
```

The first command scores the cached prices and the cached Claude outputs. `--refresh` redownloads contracts. `--claude` calls the API only for prompts whose hash is not already in the cache.

The logistic regression from the previous pass is still in `docs/market_results.json`. It is not the bot. On 56 post-cutoff contracts its Brier is 0.231 against the market's 0.196, difference +0.035, interval -0.010 to +0.076.

## How the test is built

Data is Yahoo Finance adjusted close from the chart endpoint, cached as CSV under `data/prices/` (QQQ, SPY, IEF, BIL, and `^IRX` as `IRX.csv`). Adjusted close includes splits and dividends. The cash rate is the 13-week T-bill yield, lagged one session, divided by 100 and by 252. Gaps fall back to the lagged return of BIL. The locked-test panel runs from 1999-01-04 through 2026-12-08. The history study also uses `^NDX` from 1990-01-02, VFITX from 1991-10-28, and `^IRX` back to 1990-01-02. Adjusted opens on QQQ, SPY, IEF, and BIL were attached without replacing the stored adjusted closes: each open is the Yahoo raw open times the stored adjusted close, divided by the Yahoo raw close.

`config/evaluation.toml` holds the split dates, the cost assumptions, and the grid. Those values were fixed before the test metrics were read.

Execution:

- A signal at the close of day t may use prices and returns through t only.
- The resulting weights earn the close-to-close return from t to t+1.
- Rebalance is every 5 trading days. Between rebalances, weights drift with returns.
- Turnover is half the sum of absolute weight changes, including cash, so a 100% rotation counts as 1.0 notional.
- Cash below zero pays the T-bill rate plus the borrow spread. Residual cash earns the T-bill rate.
- The entry cost is inside the first day's return, measured from a starting value of 1.

The trend rule, when the index is above its moving average, holds `min(cap, vol_target / realized_vol)` in QQQ and puts any uninvested remainder in IEF. Below the average it holds IEF. Realized vol is the sample standard deviation of the last 21 daily returns, annualized. If IEF is not yet listed, the history study holds VFITX, and cash only when VFITX is not tradable either. The locked test starts in 2016, when IEF is already listed, so that proxy is not in the test table.

The regression predicts the next 5-session QQQ excess return (compounded price return minus compounded T-bill). Features, all known at the decision close, are trailing QQQ returns at 5, 21, 63, 126, and 252 sessions, distance to the 200-day average, 21-day and 63-day vol, their ratio, 21-day SPY and IEF returns, and the T-bill yield. Samples are non-overlapping and sit on the same 5-day grid as the trades, so a label ends on the next decision and does not overlap the next label. Training at a decision uses only samples whose label date is on or before that decision. Features are standardized with the training mean and standard deviation. Ridge does not penalize the intercept. The walk-forward book refits every 13 decisions. The frozen book is fit once on labels that end before the test and is not updated.

Baselines use the same dates, the same costs, and the same next-close fill:

- Buy and hold QQQ, and buy and hold SPY, entered once.
- 60/40 QQQ/IEF, reset every rebalance.
- Persistence: long QQQ for the next week if the last week's price return was positive, otherwise IEF.
- Random: each rebalance is long QQQ or IEF with equal probability. The table reports the mean of 50 seeds. Seed 0 is also stored in `docs/results.json`.
- Vol target with the trend filter forced off, using the selected vol target and cap.

Block length, bootstrap count, CSCV slices, the proxy tickers, and the history dates are in `config/evaluation.toml`. They were set before the uncertainty, deflated Sharpe, CSCV, SPA, walk-forward, regime, regression, cost, and next-open numbers were read. The definitions are in the result section.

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

## Crypto funding carry

The carry book is long the spot coin and short the USD-M perpetual for the same dollar notional. Price changes cancel except for the basis. The short receives funding when the rate is positive and pays it when the rate is negative. The dashboard page is not this study. That page still reads the short public OKX history. The numbers here are from `python -m src.carry`.

Binance's fapi and spot REST returned HTTP 451 from this environment, and Bybit returned HTTP 403. The OKX public funding history answered, and paging it returned 274 settlements back to 2026-09-08, which is too short for a locked test. Deribit's public history answered for the inverse perpetual. That contract pays funding continuously, so it was not mixed into a linear book. The cache is Binance's public archive, `data.binance.vision`: USD-M funding, the spot 8-hour kline open, and the mark-price 8-hour open, for BTCUSDT and ETHUSDT. A missing mark bar is filled with the USD-M last-price open. The manifest records 36 such asset-bars. The panel is 7,578 contiguous 8-hour bars from 2020-01-01 00:00 UTC through 2026-11-30 16:00 UTC, stored in `data/carry/panel.csv`. The study reads that file and does not use the network unless you pass `--refresh`.

The signal needs 21 settled rates, so the first validation decision is 2020-01-07 16:00 UTC. Validation scores settlements through 2022-12-31 16:00 UTC. The test is 2023-01-01 00:00 UTC through 2026-11-30 16:00 UTC: 1,430 UTC days and 4,289 intervals. The entry hurdle and the asset set were chosen only on validation. The rule was maximum validation excess Sharpe, then a shallower validation drawdown, then fewer assets, then a higher hurdle. Lookback (21 settlements), the exit level (half the entry hurdle), the 5% hedge band, 10% initial margin, 5% maintenance, and the fee schedule were fixed in `config/carry.toml` and were not searched.

At each settlement the signal is the mean of the last 21 funding rates, including the rate just printed, annualized with 3 times 365. The position chosen there earns the next settlement, not the one just observed. Tests lock that lag. Spot notional is equity divided by 1.10, and the short posts 10% of perp notional as margin, so the coin and the margin together use the equity allocated to that asset. Posted margin earns nothing. Idle USDT earns the lagged 13-week T-bill (`^IRX`: the last print whose session date is strictly before the decision's UTC date, carried across weekends). Excess return subtracts that T-bill on the whole book, including capital posted as margin. A parallel move that leaves perp-wallet cash under 5% of perp notional is resized back to equal dollar notionals, and so is a hedge gap wider than 5%. Fees are the Binance VIP 0 taker schedule, 10 bps on spot and 5 bps on the perpetual, plus 1 bp of slippage on each leg. Spot maker on that schedule is also 10 bps, so the spot cost is not a maker discount. Slippage is an assumption for a small BTC or ETH order, not a measured impact.

This path does not include exchange default, auto-deleveraging, an insurance-fund shortfall, or a withdrawal halt. A venue failure can take the collateral. That risk is not in the Sharpe ratio.

Excess Sharpe is `mean(daily return - compounded lagged T-bill) / sample standard deviation of that excess * sqrt(365)`. A day compounds the 8-hour bars that settle on that UTC date. The interval is a circular block bootstrap with 21-day blocks, 2,000 draws, and the 2.5 and 97.5 percentiles. Cash earns the T-bill and nothing else, so its excess is zero and its interval is degenerate.

The validation winner is ETH only, with a 10% entry hurdle. Validation excess Sharpe was 6.50, validation CAGR 20.9%, validation max drawdown -4.7%. Mean funding in that window was 17.4% APR for BTC and 22.0% APR for ETH.

| Book | CAGR | Excess Sharpe | 95% interval | Max drawdown | Vol |
| --- | ---: | ---: | --- | ---: | ---: |
| Funding carry, ETH, 10% hurdle | 6.4% | 3.17 | 1.06 to 5.16 | -0.23% | 0.55% |
| Same book, fees set to zero | 7.2% | 5.71 | 4.23 to 7.17 | -0.15% | 0.44% |
| Same book, short fully funded | 5.1% | 1.53 | -0.67 to 3.54 | -0.13% | 0.32% |
| Cash at the T-bill | 4.6% | 0.00 | 0.00 to 0.00 | 0 | 0 |
| Buy and hold BTC | 38.3% | 0.85 | -0.22 to 1.92 | -53.6% | 44.4% |

What this says:

- After costs the carry compounded at 6.4% against 4.6% for T-bills. Total return over the test is 27.5% for the carry, 19.1% for cash, and 255.6% for BTC. The carry finished ahead of cash and far behind BTC.
- The carry's excess-Sharpe interval is 1.06 to 5.16 and excludes zero. BTC's interval is -0.22 to 1.92 and includes zero. Carry minus BTC on excess Sharpe is 2.32, with an interval of 0.02 to 4.61. The lower end is just above zero. That comparison is risk-adjusted. BTC's wealth path peaks on 2025-10-06 and troughs on 2026-11-21, a drawdown of -53.6%.
- The Sharpe is high because the variance is tiny, not because the return is large. The book is in the market for 33.0% of test settlements. A day left in T-bills is a small positive day, which is why 95.9% of test days are up. Most of that hit rate is the cash rate.
- Fees remove 0.84 percentage points of CAGR (7.2% with zero cost, 6.4% with the taker schedule). Cumulative fees are 3.4% of starting capital. Cumulative funding credited is 17.1% of starting capital. Turnover, defined as half the sum of spot and perp notional traded, divided by average equity, is 4.46 times per year. No maintenance flatten fired.
- Fully funding the short (initial margin 100%, so each leg's notional is half of equity) cuts test CAGR to 5.1% and excess Sharpe to 1.53. The interval is -0.67 to 3.54 and includes zero. Beating cash in this sample depends on posting 10% margin on the perp rather than funding both legs in full.
- Across all 18 pre-specified configs, test excess Sharpe ran from -0.61 to 4.32. The 4.32 config was ETH with a 15% hurdle. It was not the validation winner. Holding both coins whenever trailing funding was positive had test CAGR 4.0% and excess Sharpe -0.61, which is worse than cash. Mean settled funding in the test was 7.2% APR for BTC and 7.2% for ETH. 13.5% of BTC settlements and 14.3% of ETH settlements were negative. The validation Sharpe of 6.50 was a richer regime than the one the test actually delivered.

Negative funding inside the test is small. ETH's worst run is 2026-04-23 08:00 UTC to 2026-04-28 08:00 UTC, 16 settlements, sum of rates -0.000975. Over those timestamps the carry's equity moved with cash, so the selected book was flat and did not pay that spell. The worst single ETH print in the test is -0.000365 on 2026-02-23 08:00 UTC. The strategy's own worst drawdown is -0.23%, from the 2026-08-26 00:00 UTC peak to the 2026-09-01 16:00 UTC trough. Cash returned +0.068% between those same two timestamps. The largest absolute basis in the test is 0.49% for BTC and 0.39% for ETH, both at 2023-07-31 00:00 UTC.

The worst funding in the archive is not in the test. It is in the validation window that chose the hurdle. BTC's worst run is 2020-03-12 16:00 UTC to 2020-03-20 08:00 UTC, 24 settlements, sum of rates -0.0104, and the print on 2020-03-13 08:00 UTC is -0.30%. That week is the March 2020 crash. ETH's worst single print is -0.356% on 2021-05-19 16:00 UTC. ETH's worst run is 2022-09-08 08:00 UTC to 2022-09-16 08:00 UTC, 25 settlements, sum of rates -0.0135, the week of the Ethereum merge. A test that starts in 2023 does not include those spells.

A block of 21 days can be shorter than a funding regime, so the interval can be too narrow. The drop from a 6.50 validation Sharpe to 3.17 on the test is the clearer warning. Choosing among 18 configs still peeks at the validation window. The 0.23% test drawdown is the worst peak-to-trough on this path. It is not a claim that the trade cannot lose more. The 2020 and 2021 prints show a single settlement can cost 0.3% of notional, and those prints were visible when the hurdle was chosen.

Figures below are the files written by `python -m src.carry`. The same numbers are in `docs/carry_results.json`.

![Locked test equity versus cash and BTC](docs/figures/carry_test_equity.png)

![Locked test drawdowns](docs/figures/carry_test_drawdown.png)

![Locked test excess Sharpe with block bootstrap intervals](docs/figures/carry_test_sharpe.png)

![Settled funding APR in the locked test](docs/figures/carry_test_funding.png)

```bash
python -m src.carry
python -m src.carry --refresh
```

The first command reads the cache. `--refresh` re-downloads the archive and rewrites the panel.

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

The crypto page paper-trades a funding carry from the short public OKX history. That run is not the locked test above. Use `python -m src.carry` for the table.

Layout:

```
src/evaluation/     locked ETF study, CLI is python -m src.evaluation
src/carry/          locked funding-carry study, CLI is python -m src.carry
src/quant/          paper book and dashboard backtest, same signal function
src/crypto/         funding-carry paper book, short OKX history
src/prediction/     LLM probability, shrinkage, edge after the spread
src/risk/           fractional Kelly and account limits
src/paper_trading/  prediction-market paper fills and scorekeeping
config/evaluation.toml
config/carry.toml
data/prices/        cached adjusted closes used by the ETF study
data/carry/         cached 8h funding, spot, and perp prices
data/markets/       resolved contracts, pre-resolution prices, and cached Claude outputs
docs/figures/       charts committed from the studies
docs/results.json   ETF metrics, grid, and curves
docs/carry_results.json  funding-carry metrics, grid, and curves
docs/market_results.json  resolved-contract metrics
```

## Limitations

- On the locked test, the Sharpe, CAGR, and drawdown gaps versus QQQ all have 95% bootstrap intervals that include zero. From 2000 the CAGR and Sharpe gaps versus QQQ also include zero. The drawdown gap in that longer window stays positive in the bootstrap, and the point estimate sits on the edge of the interval because resamples do not rebuild the -83% crash.
- The 27 configs have average correlation 0.94. The deflated Sharpe ratio on the validation window is 0.946 against a hurdle of 0.21, because the Sharpes hardly differ. PBO is 0.373. Hansen's SPA p-value is 1 on the validation window and on the test: every config had a lower average return than QQQ. The drop from a 1.02 validation Sharpe to 0.78 on the test is still the selection cost.
- QQQ, SPY, and IEF are today's tickers. That is mild survivorship bias. VFITX is a mutual fund, not IEF, and the 1992 to 1999 selection uses the Nasdaq-100 price index, so that Sharpe omits dividends.
- A next-open fill lowers the test Sharpe from 0.78 to 0.73. Seven bps one way is still an assumption, not a measured spread. At zero cost the rule's Sharpe is 0.794 against QQQ's 0.786, and its CAGR is 14.4% against 19.0%.
- Daily alpha versus QQQ has a t-stat of 1.23. Adding IEF and a 12-month timing residual does not push it past 1.39. The block length of 21 was set in advance. Regime labels are descriptive: bear means the prior year was down, and on this test those days include the rebound the filter sat out.
- The ridge model has no edge against a forecast of zero. Publishing its coefficients is documentation of a negative result, not a feature-importance discovery.
- Claude's edge over the market on these 82 contracts is smaller than the bootstrap noise. Weather is 37 of the 82, and those contracts are correlated, so the interval is too narrow. Two Kelly trades are not a track record.
- Google News RSS is a stand-in for the live Reuters and BBC feeds, which cannot be rewound. Five contracts had no dated article. Claude still saw the market price, which is what the app prompt does, so part of the score is agreement with the market rather than independent information.
- The resolved-contract bootstrap treats contracts as independent. Weather days and games in the same week are not. The interval is too narrow for that reason.
- Polymarket rows use an assumed 1 cent half-spread because the history endpoint returns trades. Kalshi fees use the July 2026 taker schedule, multiplier 0.07, including on Polymarket rows only when their stored multiplier is that value. Polymarket rows in this cache use a fee multiplier of 0 and pay the assumed spread instead.
- The prediction-market bot's in-app Brier score, once paper trades close, still infers the outcome from the sign of PnL rather than from the exchange settlement. The resolved-contract study uses the settlement.
- The prediction-market metrics page used to call mean closed-trade PnL over its standard deviation a Sharpe ratio. The card is now "PnL mean/std". It is not an annualized return Sharpe.
- Live paper rebalance uses the previous session's signal and the latest close, which matches the study's lag. Its financing series is not identical to the study's lagged `^IRX` series.
- This is not a trading system and it is not advice.
