from __future__ import annotations

import datetime as dt

import numpy as np

from src.evaluation.backtest import simulate
from src.evaluation.metrics import performance
from src.evaluation.panel import simple_returns
from src.quant.data import PricePanel
from src.quant.strategy import StrategyParams, target_weights


def _dates(stamps: list[int]) -> list[dt.date]:
    return [dt.datetime.fromtimestamp(int(stamp), tz=dt.UTC).date() for stamp in stamps]


def _month_ends(dates: list[dt.date]) -> list[int]:
    ends: list[int] = []
    for index in range(1, len(dates)):
        if dates[index].month != dates[index - 1].month:
            ends.append(index - 1)
    if dates:
        ends.append(len(dates) - 1)
    return ends


def _cash_rate(panel: PricePanel) -> np.ndarray:
    returns = simple_returns(panel.prices)
    rate = np.full(panel.T, 0.01 / 252.0)
    if "BIL" in panel.tickers:
        proxy = returns[:, panel.tickers.index("BIL")]
        for index in range(1, panel.T):
            if np.isfinite(proxy[index - 1]):
                rate[index] = float(proxy[index - 1])
    return rate


def _decision_indices(panel: PricePanel, params: StrategyParams, dates: list[dt.date]) -> list[int]:
    if params.name == "tvtrend":
        start = max(params.sma_window, params.tv_vol_window)
        return [index for index in range(start, panel.T) if index % 5 == 0]
    ready = max(max(params.lookbacks), params.sma_window)
    return [index for index in _month_ends(dates) if index >= ready]


def _targets_for(
    panel: PricePanel, params: StrategyParams, decisions: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    targets = np.zeros_like(panel.prices, dtype=float)
    mask = np.zeros(panel.T, dtype=bool)
    for index in decisions:
        mask[index] = True
        for ticker, weight in target_weights(panel, index, params).items():
            if ticker in panel.tickers:
                targets[index, panel.tickers.index(ticker)] = float(weight)
    return (targets, mask)


def _slice_metrics(
    path_dates: list[dt.date],
    path_returns: np.ndarray,
    path_rf: np.ndarray,
    start: dt.date,
) -> dict[str, float]:
    keep = np.array([day >= start for day in path_dates], dtype=bool)
    if int(keep.sum()) < 30:
        return performance(np.zeros(0), np.zeros(0))
    return performance(path_returns[keep], path_rf[keep])


def run_backtest(
    panel: PricePanel,
    params: StrategyParams,
    benchmark: str = "SPY",
    oos_start: str = "2016-01-01",
) -> dict:
    if panel.T < 300:
        return {"error": "insufficient history"}
    dates = _dates(panel.dates)
    returns = simple_returns(panel.prices)
    rf = _cash_rate(panel)
    decisions = _decision_indices(panel, params, dates)
    if len(decisions) < 2:
        return {"error": "insufficient history"}
    targets, mask = _targets_for(panel, params, decisions)
    first = decisions[0] + 1
    last = panel.T - 1
    cost_rate = (params.cost_bps + params.slippage_bps) / 10000.0
    path = simulate(dates, returns, rf, targets, mask, first, last, cost_rate, 0.01)
    bench_col = panel.tickers.index(benchmark) if benchmark in panel.tickers else 0
    bench_targets = np.zeros_like(targets)
    bench_targets[decisions[0], bench_col] = 1.0
    bench_mask = np.zeros(panel.T, dtype=bool)
    bench = simulate(dates, returns, rf, bench_targets, bench_mask, first, last, cost_rate, 0.01)
    split = dt.date.fromisoformat(oos_start)
    full = performance(path.daily_returns, path.rf)
    bench_full = performance(bench.daily_returns, bench.rf)
    since = _slice_metrics(path.dates, path.daily_returns, path.rf, split)
    bench_since = _slice_metrics(bench.dates, bench.daily_returns, bench.rf, split)
    step = max(1, len(path.dates) // 800)
    curve = []
    for offset in range(0, len(path.dates), step):
        stamp = panel.dates[first + offset] if first + offset < panel.T else panel.dates[-1]
        curve.append(
            {
                "t": int(stamp),
                "eq": float(path.equity[offset + 1]),
                "bench": float(bench.equity[offset + 1]),
            }
        )
    return {
        "tickers": panel.tickers,
        "start": int(panel.dates[first]),
        "end": int(panel.dates[last]),
        "n_days": int(path.daily_returns.size),
        "avg_turnover": float(path.turnover_per_year),
        "full": {
            "cagr": full["cagr"],
            "vol": full["vol"],
            "sharpe": full["excess_sharpe"],
            "sortino": full["sortino"],
            "max_drawdown": full["max_drawdown"],
            "calmar": full["calmar"],
        },
        "oos": {
            "cagr": since["cagr"],
            "sharpe": since["excess_sharpe"],
            "max_drawdown": since["max_drawdown"],
        },
        "benchmark_full": {
            "cagr": bench_full["cagr"],
            "sharpe": bench_full["excess_sharpe"],
            "max_drawdown": bench_full["max_drawdown"],
        },
        "benchmark_oos": {
            "cagr": bench_since["cagr"],
            "sharpe": bench_since["excess_sharpe"],
            "max_drawdown": bench_since["max_drawdown"],
        },
        "curve": curve,
        "final_equity": float(path.equity[-1]),
    }
