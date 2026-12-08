from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np


@dataclass
class PathResult:
    dates: list[dt.date]
    daily_returns: np.ndarray
    rf: np.ndarray
    equity: np.ndarray
    weight_used: np.ndarray
    decision_index: np.ndarray
    turnover_per_year: float


def split_open_close(closes: np.ndarray, opens: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    gap = np.zeros_like(closes, dtype=float)
    intra = np.zeros_like(closes, dtype=float)
    previous = closes[:-1]
    opened = opens[1:]
    closed = closes[1:]
    open_ok = np.isfinite(opened) & (opened > 0) & np.isfinite(previous) & (previous > 0)
    close_ok = np.isfinite(closed) & (closed > 0) & open_ok
    full_ok = np.isfinite(closed) & (closed > 0) & np.isfinite(previous) & (previous > 0)
    gap[1:] = np.where(open_ok, opened / previous - 1.0, 0.0)
    intraday = np.where(
        close_ok, closed / opened - 1.0, np.where(full_ok, closed / previous - 1.0, 0.0)
    )
    intra[1:] = intraday
    missing = int(np.sum(full_ok & ~open_ok))
    return gap, intra, missing


def one_way_turnover(
    current: np.ndarray, current_cash: float, target: np.ndarray, target_cash: float
) -> float:
    traded = float(np.abs(target - current).sum() + abs(target_cash - current_cash))
    return 0.5 * traded


def rebalance_mask(length: int, every: int, first_index: int) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    start = max(0, first_index)
    for index in range(start, length):
        if index % every == 0:
            mask[index] = True
    return mask


def simulate(
    dates: list[dt.date],
    asset_returns: np.ndarray,
    rf: np.ndarray,
    targets: np.ndarray,
    rebalance: np.ndarray,
    first_return: int,
    last_return: int,
    cost_rate: float,
    borrow_spread: float,
) -> PathResult:
    if first_return < 1 or last_return < first_return:
        raise ValueError("return window is empty")
    asset_count = asset_returns.shape[1]
    entry = first_return - 1
    initial = 1.0
    holdings = np.zeros(asset_count, dtype=float)
    cash_value = initial
    target = np.asarray(targets[entry], dtype=float)
    target_cash = 1.0 - float(target.sum())
    traded = one_way_turnover(np.zeros(asset_count), 1.0, target, target_cash)
    wealth = initial * (1.0 - traded * cost_rate)
    holdings = target * wealth
    cash_value = target_cash * wealth
    turnovers = [traded]
    daily: list[float] = []
    used: list[np.ndarray] = []
    decisions: list[int] = []
    out_dates: list[dt.date] = []
    out_rf: list[float] = []
    borrow_daily = borrow_spread / 252.0
    last_decision = entry
    previous = initial
    for index in range(first_return, last_return + 1):
        out_dates.append(dates[index])
        out_rf.append(float(rf[index]))
        decisions.append(last_decision)
        if wealth <= 1e-12:
            daily.append(0.0)
            used.append(np.zeros(asset_count, dtype=float))
            previous = wealth
            continue
        used.append(holdings / wealth)
        step = np.asarray(asset_returns[index], dtype=float)
        step = np.where(np.isfinite(step), step, 0.0)
        rate = float(rf[index])
        cash_rate = rate + (borrow_daily if cash_value < 0 else 0.0)
        holdings = holdings * (1.0 + step)
        cash_value = cash_value * (1.0 + cash_rate)
        wealth = float(holdings.sum() + cash_value)
        if bool(rebalance[index]) and index < last_return and (wealth > 0):
            gross = wealth
            current = holdings / gross
            current_cash = cash_value / gross
            nxt = np.asarray(targets[index], dtype=float)
            nxt_cash = 1.0 - float(nxt.sum())
            traded = one_way_turnover(current, current_cash, nxt, nxt_cash)
            wealth = gross * (1.0 - traded * cost_rate)
            holdings = nxt * wealth
            cash_value = nxt_cash * wealth
            turnovers.append(traded)
            last_decision = index
        if previous > 0:
            daily.append(wealth / previous - 1.0)
        else:
            daily.append(0.0)
        if wealth <= 1e-12:
            wealth = 0.0
            holdings = np.zeros(asset_count, dtype=float)
            cash_value = 0.0
        previous = wealth
    returns = np.asarray(daily, dtype=float)
    years = max(returns.size / 252.0, 1e-09)
    equity = np.empty(returns.size + 1, dtype=float)
    equity[0] = 1.0
    level = 1.0
    for i, value in enumerate(returns):
        level *= 1.0 + float(value)
        equity[i + 1] = level
    return PathResult(
        dates=out_dates,
        daily_returns=returns,
        rf=np.asarray(out_rf, dtype=float),
        equity=equity,
        weight_used=np.vstack(used) if used else np.zeros((0, asset_count)),
        decision_index=np.asarray(decisions, dtype=int),
        turnover_per_year=float(sum(turnovers) / years),
    )


def simulate_next_open(
    dates: list[dt.date],
    gap_returns: np.ndarray,
    intraday_returns: np.ndarray,
    rf: np.ndarray,
    targets: np.ndarray,
    rebalance: np.ndarray,
    first_return: int,
    last_return: int,
    cost_rate: float,
    borrow_spread: float,
) -> PathResult:
    if first_return < 1 or last_return < first_return:
        raise ValueError("return window is empty")
    asset_count = gap_returns.shape[1]
    holdings = np.zeros(asset_count, dtype=float)
    cash_value = 1.0
    wealth = 1.0
    previous = 1.0
    started = False
    turnovers: list[float] = []
    daily: list[float] = []
    used: list[np.ndarray] = []
    decisions: list[int] = []
    out_dates: list[dt.date] = []
    out_rf: list[float] = []
    borrow_daily = borrow_spread / 252.0
    last_decision = first_return - 1
    for index in range(first_return, last_return + 1):
        out_dates.append(dates[index])
        out_rf.append(float(rf[index]))
        if started and wealth > 1e-12:
            step_gap = np.asarray(gap_returns[index], dtype=float)
            step_gap = np.where(np.isfinite(step_gap), step_gap, 0.0)
            holdings = holdings * (1.0 + step_gap)
            wealth = float(holdings.sum() + cash_value)
        fill = (not started) or bool(rebalance[index - 1])
        if fill and wealth > 1e-12:
            gross = wealth
            if started:
                current = holdings / gross
                current_cash = cash_value / gross
            else:
                current = np.zeros(asset_count, dtype=float)
                current_cash = 1.0
            nxt = np.asarray(targets[index - 1], dtype=float)
            nxt_cash = 1.0 - float(nxt.sum())
            traded = one_way_turnover(current, current_cash, nxt, nxt_cash)
            wealth = gross * (1.0 - traded * cost_rate)
            holdings = nxt * wealth
            cash_value = nxt_cash * wealth
            turnovers.append(traded)
            last_decision = index - 1
        decisions.append(last_decision)
        if wealth <= 1e-12:
            daily.append(0.0)
            used.append(np.zeros(asset_count, dtype=float))
            previous = 0.0
            started = True
            holdings = np.zeros(asset_count, dtype=float)
            cash_value = 0.0
            wealth = 0.0
            continue
        used.append(holdings / wealth)
        step_day = np.asarray(intraday_returns[index], dtype=float)
        step_day = np.where(np.isfinite(step_day), step_day, 0.0)
        holdings = holdings * (1.0 + step_day)
        rate = float(rf[index])
        cash_rate = rate + (borrow_daily if cash_value < 0 else 0.0)
        cash_value = cash_value * (1.0 + cash_rate)
        wealth = float(holdings.sum() + cash_value)
        if previous > 0:
            daily.append(wealth / previous - 1.0)
        else:
            daily.append(0.0)
        previous = wealth
        started = True
        if wealth <= 1e-12:
            wealth = 0.0
            holdings = np.zeros(asset_count, dtype=float)
            cash_value = 0.0
            previous = 0.0
    returns = np.asarray(daily, dtype=float)
    years = max(returns.size / 252.0, 1e-09)
    equity = np.empty(returns.size + 1, dtype=float)
    equity[0] = 1.0
    level = 1.0
    for i, value in enumerate(returns):
        level *= 1.0 + float(value)
        equity[i + 1] = level
    return PathResult(
        dates=out_dates,
        daily_returns=returns,
        rf=np.asarray(out_rf, dtype=float),
        equity=equity,
        weight_used=np.vstack(used) if used else np.zeros((0, asset_count)),
        decision_index=np.asarray(decisions, dtype=int),
        turnover_per_year=float(sum(turnovers) / years),
    )
