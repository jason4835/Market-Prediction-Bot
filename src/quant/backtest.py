"""Vectorized backtester for the TFCSM strategy.

Realistic assumptions:
  - Signals computed on data through the rebalance date; weights take effect
    the NEXT day (no look-ahead).
  - Monthly rebalance (last trading day of each month).
  - Transaction cost = turnover x cost_bps applied on rebalance.
  - Adjusted close => total return (dividends reinvested).

Known limitation (stated honestly): the universe is today's ETFs, so there is
mild survivorship/selection bias. For a fixed liquid-ETF universe this is small,
but it means live results can differ. The month of paper trading exists to
confirm the live path tracks this backtest.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from src.quant.data import PricePanel
from src.quant.strategy import StrategyParams, target_weights


def _month_end_indices(dates: list[int]) -> list[int]:
    out = []
    d = [dt.date.fromtimestamp(t) for t in dates]
    for i in range(1, len(d)):
        if d[i].month != d[i - 1].month:
            out.append(i - 1)
    if dates:
        out.append(len(dates) - 1)
    return out


def _metrics(equity: np.ndarray, start: int = 0) -> dict:
    e = equity[start:]
    if len(e) < 30 or e[0] <= 0:
        return {"cagr": 0, "vol": 0, "sharpe": 0, "sortino": 0, "max_drawdown": 0, "calmar": 0}
    e = e / e[0]
    years = len(e) / 252.0
    cagr = float(e[-1] ** (1 / years) - 1)
    dr = e[1:] / e[:-1] - 1
    vol = float(dr.std() * np.sqrt(252))
    sharpe = float((dr.mean() * 252) / vol) if vol > 0 else 0.0
    downside = dr[dr < 0].std() * np.sqrt(252)
    sortino = float((dr.mean() * 252) / downside) if downside > 0 else 0.0
    peak = np.maximum.accumulate(e)
    maxdd = float(((e - peak) / peak).min())
    calmar = float(cagr / abs(maxdd)) if maxdd < 0 else 0.0
    return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "sortino": sortino,
            "max_drawdown": maxdd, "calmar": calmar}


def run_backtest(panel: PricePanel, params: StrategyParams, benchmark: str = "SPY",
                 oos_start: str = "2018-01-01") -> dict:
    P = panel.prices
    ret = panel.returns()
    T, N = panel.T, panel.N
    if T < 300:
        return {"error": "insufficient history"}

    # tvtrend reweights weekly (vol estimates barely move day-to-day, so weekly
    # captures the vol-targeting benefit at ~1/5 the turnover/cost); tfcsm
    # rebalances monthly.
    if params.name == "tvtrend":
        rebal = set(range(0, T, 5))
    else:
        rebal = set(_month_end_indices(panel.dates))
    cash_j = panel.tickers.index(params.cash_ticker) if params.cash_ticker in panel.tickers else 0
    cost = params.cost_bps / 10000.0

    # Risk-free / financing series (BIL daily return; ~1%/yr when unavailable).
    if "BIL" in panel.tickers:
        bil = ret[:, panel.tickers.index("BIL")]
        rf = np.where(panel.prices[:, panel.tickers.index("BIL")] > 0, bil, 0.01 / 252)
    else:
        rf = np.full(T, 0.01 / 252)
    borrow_spread = 0.01 / 252  # margin financing premium over T-bills

    w = np.zeros(N)
    w[cash_j] = 1.0
    eq = np.ones(T)
    turnovers = []
    for i in range(1, T):
        port_r = float(np.dot(w, ret[i]))
        gross = float(w.sum())
        if gross > 1.0:  # leverage financing cost on the borrowed portion
            port_r -= (gross - 1.0) * (rf[i] + borrow_spread)
        # Drift weights as fractions of (grown) equity — exact for leverage:
        #   w_i' = w_i*(1+r_i) / (1+port_r)
        denom = 1.0 + port_r
        if denom > 0:
            w = w * (1 + ret[i]) / denom
        c = 0.0
        if (i - 1) in rebal:
            tgt = np.zeros(N)
            for tk, wt in target_weights(panel, i - 1, params).items():
                if tk in panel.tickers:
                    tgt[panel.tickers.index(tk)] = wt
            to = float(np.abs(tgt - w).sum())
            turnovers.append(to)
            c = to * cost
            w = tgt
        eq[i] = eq[i - 1] * (1 + port_r - c)

    bench_j = panel.tickers.index(benchmark) if benchmark in panel.tickers else cash_j
    bench = np.cumprod(1 + ret[:, bench_j])
    bench = bench / bench[0]

    # OOS split
    oos_idx = 0
    target = dt.date.fromisoformat(oos_start)
    for i, t in enumerate(panel.dates):
        if dt.date.fromtimestamp(t) >= target:
            oos_idx = i
            break

    # Downsample equity curves for transport/plotting (weekly points).
    step = max(1, T // 800)
    curve = [{"t": int(panel.dates[i]), "eq": float(eq[i]), "bench": float(bench[i])}
             for i in range(0, T, step)]

    return {
        "tickers": panel.tickers,
        "start": int(panel.dates[0]),
        "end": int(panel.dates[-1]),
        "n_days": T,
        "avg_turnover": float(np.mean(turnovers)) if turnovers else 0.0,
        "full": _metrics(eq),
        "oos": _metrics(eq, oos_idx),
        "benchmark_full": _metrics(bench),
        "benchmark_oos": _metrics(bench, oos_idx),
        "curve": curve,
        "final_equity": float(eq[-1]),
    }
