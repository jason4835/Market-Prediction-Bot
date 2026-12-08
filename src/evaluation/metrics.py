from __future__ import annotations

import math

import numpy as np

TRADING_DAYS = 252.0


def equity_from_returns(daily_returns: np.ndarray, start: float = 1.0) -> np.ndarray:
    curve = np.empty(daily_returns.shape[0] + 1, dtype=float)
    level = float(start)
    curve[0] = level
    for i, value in enumerate(daily_returns):
        level *= 1.0 + float(value)
        curve[i + 1] = level
    return curve


def max_drawdown(equity: np.ndarray) -> float:
    if equity.size == 0:
        return 0.0
    peak = float(equity[0])
    worst = 0.0
    for value in equity:
        level = float(value)
        peak = max(peak, level)
        if peak > 0.0:
            worst = min(worst, level / peak - 1.0)
    return float(worst)


def performance(daily_returns: np.ndarray, rf: np.ndarray) -> dict[str, float]:
    returns = np.asarray(daily_returns, dtype=float)
    rates = np.asarray(rf, dtype=float)
    empty = {
        "cagr": 0.0,
        "vol": 0.0,
        "excess_sharpe": 0.0,
        "sortino": 0.0,
        "max_drawdown": 0.0,
        "calmar": 0.0,
        "total_return": 0.0,
        "hit_rate": 0.0,
        "n_days": 0.0,
    }
    if returns.size == 0:
        return empty
    curve = equity_from_returns(returns)
    years = returns.size / TRADING_DAYS
    growth = float(curve[-1] / curve[0])
    if years <= 0 or growth <= 0:
        compound = -1.0 if growth <= 0 else 0.0
    else:
        compound = float(growth ** (1.0 / years) - 1.0)
    excess = returns - rates
    deviation = float(excess.std(ddof=1)) if excess.size > 1 else 0.0
    mean_excess = float(excess.mean())
    sharpe = float(mean_excess / deviation * math.sqrt(TRADING_DAYS)) if deviation > 0 else 0.0
    downside = excess[excess < 0]
    down_std = float(downside.std(ddof=1)) if downside.size > 1 else 0.0
    sortino = float(mean_excess / down_std * math.sqrt(TRADING_DAYS)) if down_std > 0 else 0.0
    drawdown = max_drawdown(curve)
    calmar = float(compound / abs(drawdown)) if drawdown < 0 else 0.0
    winners = float(np.mean(returns > 0)) if returns.size else 0.0
    return {
        "cagr": compound,
        "vol": float(deviation * math.sqrt(TRADING_DAYS)),
        "excess_sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": drawdown,
        "calmar": calmar,
        "total_return": float(growth - 1.0),
        "hit_rate": winners,
        "n_days": float(returns.size),
    }


def forecast_scores(
    predicted: np.ndarray, realized: np.ndarray, persistence: np.ndarray
) -> dict[str, float]:
    pred = np.asarray(predicted, dtype=float)
    real = np.asarray(realized, dtype=float)
    persist = np.asarray(persistence, dtype=float)
    mask = np.isfinite(pred) & np.isfinite(real) & np.isfinite(persist)
    pred = pred[mask]
    real = real[mask]
    persist = persist[mask]
    if pred.size == 0:
        return {
            "n": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "corr": 0.0,
            "directional_accuracy": 0.0,
            "persistence_mae": 0.0,
            "persistence_directional_accuracy": 0.0,
            "naive_mae": 0.0,
        }
    error = pred - real
    active = real != 0
    if active.any():
        direction = float(np.mean((pred[active] > 0) == (real[active] > 0)))
        persist_direction = float(np.mean((persist[active] > 0) == (real[active] > 0)))
    else:
        direction = 0.0
        persist_direction = 0.0
    if pred.size > 2 and float(pred.std()) > 0 and (float(real.std()) > 0):
        corr = float(np.corrcoef(pred, real)[0, 1])
    else:
        corr = 0.0
    return {
        "n": float(pred.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(math.sqrt(float(np.mean(error**2)))),
        "corr": corr,
        "directional_accuracy": direction,
        "persistence_mae": float(np.mean(np.abs(persist - real))),
        "persistence_directional_accuracy": persist_direction,
        "naive_mae": float(np.mean(np.abs(real))),
    }
