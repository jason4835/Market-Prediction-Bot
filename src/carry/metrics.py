from __future__ import annotations

import datetime as dt
import math

import numpy as np

from src.evaluation.metrics import equity_from_returns, max_drawdown


def _usable(excess: np.ndarray) -> np.ndarray:
    sample = np.asarray(excess, dtype=float)
    if sample.size < 2 or float(sample.std(ddof=1)) <= 1e-12:
        return np.zeros(sample.shape, dtype=float)
    return sample


def excess_sharpe(excess: np.ndarray, periods_per_year: float) -> float:
    sample = _usable(excess)
    if sample.size < 2:
        return 0.0
    deviation = float(sample.std(ddof=1))
    if deviation <= 1e-12:
        return 0.0
    return float(sample.mean() / deviation * math.sqrt(periods_per_year))


def _row_sharpe(samples: np.ndarray, periods_per_year: float) -> np.ndarray:
    mean = samples.mean(axis=1)
    variance = samples.var(axis=1, ddof=1)
    out = np.zeros(samples.shape[0], dtype=float)
    valid = variance > 0.0
    out[valid] = mean[valid] / np.sqrt(variance[valid]) * math.sqrt(periods_per_year)
    return out


def _block_indices(n: int, block: int, draws: int, seed: int) -> np.ndarray:
    width = max(1, block)
    n_blocks = int(math.ceil(n / width))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, n_blocks))
    offsets = np.arange(width)
    picked = (starts[:, :, None] + offsets[None, None, :]) % n
    return picked.reshape(draws, n_blocks * width)[:, :n]


def block_bootstrap_sharpe(
    excess: np.ndarray, block: int, draws: int, seed: int, periods_per_year: float
) -> dict[str, float]:
    sample = _usable(excess)
    point = excess_sharpe(sample, periods_per_year)
    n = int(sample.size)
    empty = {
        "point": point,
        "low": point,
        "high": point,
        "draws": 0.0,
        "block": float(block),
    }
    if n < 2 or float(sample.std(ddof=1)) <= 1e-12 or draws <= 0:
        return empty
    indices = _block_indices(n, block, draws, seed)
    sharpes = _row_sharpe(sample[indices], periods_per_year)
    low, high = np.quantile(sharpes, [0.025, 0.975])
    return {
        "point": point,
        "low": float(low),
        "high": float(high),
        "draws": float(draws),
        "block": float(block),
    }


def block_bootstrap_sharpe_diff(
    left: np.ndarray,
    right: np.ndarray,
    block: int,
    draws: int,
    seed: int,
    periods_per_year: float,
) -> dict[str, float]:
    first = _usable(left)
    second = _usable(right)
    point = excess_sharpe(first, periods_per_year) - excess_sharpe(second, periods_per_year)
    n = int(first.size)
    empty = {
        "point": point,
        "low": point,
        "high": point,
        "draws": 0.0,
        "block": float(block),
    }
    if n < 2 or n != int(second.size) or draws <= 0:
        return empty
    if float(first.std(ddof=1)) <= 0.0 and float(second.std(ddof=1)) <= 0.0:
        return empty
    indices = _block_indices(n, block, draws, seed)
    diff = _row_sharpe(first[indices], periods_per_year) - _row_sharpe(
        second[indices], periods_per_year
    )
    low, high = np.quantile(diff, [0.025, 0.975])
    return {
        "point": point,
        "low": float(low),
        "high": float(high),
        "draws": float(draws),
        "block": float(block),
    }


def daily_compound(
    time_ms: np.ndarray, period_return: np.ndarray, period_rf: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    buckets: dict[str, list[int]] = {}
    for offset, stamp in enumerate(time_ms[1:]):
        day = dt.datetime.fromtimestamp(int(stamp) / 1000, tz=dt.UTC).date().isoformat()
        buckets.setdefault(day, []).append(offset)
    days = sorted(buckets)
    returns: list[float] = []
    rates: list[float] = []
    for day in days:
        growth = 1.0
        rf_growth = 1.0
        for offset in buckets[day]:
            growth *= 1.0 + float(period_return[offset])
            rf_growth *= 1.0 + float(period_rf[offset])
        returns.append(growth - 1.0)
        rates.append(rf_growth - 1.0)
    return (np.asarray(returns, dtype=float), np.asarray(rates, dtype=float), days)


def drawdown_episode(equity: np.ndarray, time_ms: np.ndarray) -> dict[str, float | str]:
    peak = float(equity[0]) if equity.size else 0.0
    peak_index = 0
    worst = 0.0
    worst_peak = 0
    worst_trough = 0
    for index, value in enumerate(equity):
        level = float(value)
        if level >= peak:
            peak = level
            peak_index = index
        if peak > 0.0:
            drawdown = level / peak - 1.0
            if drawdown < worst:
                worst = drawdown
                worst_peak = peak_index
                worst_trough = index
    return {
        "depth": worst,
        "peak": _iso(time_ms, worst_peak),
        "trough": _iso(time_ms, worst_trough),
    }


def _iso(time_ms: np.ndarray, index: int) -> str:
    if time_ms.size == 0:
        return ""
    stamp = dt.datetime.fromtimestamp(int(time_ms[index]) / 1000, tz=dt.UTC)
    return stamp.isoformat()


def performance(
    time_ms: np.ndarray,
    equity: np.ndarray,
    period_return: np.ndarray,
    period_rf: np.ndarray,
    traded_notional: np.ndarray,
    in_market: np.ndarray,
    fees: float,
    funding_pnl: np.ndarray,
    forced_flats: int,
    year_days: int,
) -> dict[str, float]:
    curve = equity_from_returns(period_return)
    drawdown = max_drawdown(curve)
    elapsed_ms = float(time_ms[-1] - time_ms[0]) if time_ms.size > 1 else 0.0
    years = elapsed_ms / (float(year_days) * 24.0 * 60.0 * 60.0 * 1000.0)
    growth = float(curve[-1] / curve[0]) if curve.size else 1.0
    if years <= 0.0 or growth <= 0.0:
        compound = -1.0 if growth <= 0.0 else 0.0
    else:
        compound = float(growth ** (1.0 / years) - 1.0)
    daily_return, daily_rf, _days = daily_compound(time_ms, period_return, period_rf)
    excess = daily_return - daily_rf
    deviation = float(excess.std(ddof=1)) if excess.size > 1 else 0.0
    if deviation <= 1e-12:
        deviation = 0.0
    sharpe = excess_sharpe(excess, float(year_days))
    mean_equity = float(np.mean(equity)) if equity.size else 1.0
    turnover = 0.0
    if years > 0.0 and mean_equity > 0.0:
        turnover = float(np.sum(traded_notional) / 2.0 / mean_equity / years)
    held = in_market[:-1] if in_market.size > 1 else in_market
    time_in = float(np.mean(held)) if held.size else 0.0
    hit = float(np.mean(daily_return > 0.0)) if daily_return.size else 0.0
    return {
        "cagr": compound,
        "vol": float(deviation * math.sqrt(float(year_days))),
        "excess_sharpe": sharpe,
        "max_drawdown": float(drawdown),
        "total_return": float(growth - 1.0),
        "hit_rate": hit,
        "n_days": float(daily_return.size),
        "n_periods": float(period_return.size),
        "time_in_market": time_in,
        "turnover_per_year": turnover,
        "fees": float(fees),
        "cumulative_funding": float(np.sum(funding_pnl)),
        "forced_flats": float(forced_flats),
        "mean_equity": mean_equity,
    }


def negative_spells(time_ms: np.ndarray, rates: np.ndarray) -> dict[str, float | str]:
    worst_sum = 0.0
    worst_start = 0
    worst_end = 0
    worst_count = 0
    min_rate = 0.0
    min_index = 0
    run_start: int | None = None
    run_sum = 0.0
    run_count = 0
    found = False
    for index, value in enumerate(rates):
        rate = float(value)
        if rate < min_rate:
            min_rate = rate
            min_index = index
        if rate < 0.0:
            if run_start is None:
                run_start = index
                run_sum = 0.0
                run_count = 0
            run_sum += rate
            run_count += 1
            continue
        if run_start is not None and (not found or run_sum < worst_sum):
            found = True
            worst_sum = run_sum
            worst_start = run_start
            worst_end = index - 1
            worst_count = run_count
        run_start = None
    if run_start is not None and (not found or run_sum < worst_sum):
        found = True
        worst_sum = run_sum
        worst_start = run_start
        worst_end = int(rates.size) - 1
        worst_count = run_count
    if not found:
        return {
            "sum_of_rates": 0.0,
            "count": 0.0,
            "start": "",
            "end": "",
            "min_rate": min_rate,
            "min_rate_time": _iso(time_ms, min_index) if rates.size else "",
        }
    return {
        "sum_of_rates": worst_sum,
        "count": float(worst_count),
        "start": _iso(time_ms, worst_start),
        "end": _iso(time_ms, worst_end),
        "min_rate": min_rate,
        "min_rate_time": _iso(time_ms, min_index),
    }
