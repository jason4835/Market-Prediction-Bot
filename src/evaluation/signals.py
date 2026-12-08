from __future__ import annotations

import math

import numpy as np


def trailing_return(prices: np.ndarray, index: int, lookback: int) -> float:
    if index < lookback:
        return float("nan")
    end = float(prices[index])
    start = float(prices[index - lookback])
    if not math.isfinite(end) or not math.isfinite(start) or start <= 0:
        return float("nan")
    return end / start - 1.0


def rolling_mean(prices: np.ndarray, index: int, window: int) -> float:
    if index < window - 1:
        return float("nan")
    sample = prices[index - window + 1 : index + 1]
    if sample.shape[0] != window or not np.all(np.isfinite(sample)):
        return float("nan")
    return float(sample.mean())


def realized_vol(returns: np.ndarray, index: int, window: int) -> float:
    if index < window:
        return float("nan")
    sample = returns[index - window + 1 : index + 1]
    if sample.shape[0] != window or not np.all(np.isfinite(sample)):
        return float("nan")
    return float(sample.std(ddof=1) * math.sqrt(252.0))


def tvtrend_weights(
    prices: np.ndarray,
    returns: np.ndarray,
    index: int,
    index_col: int,
    bond_col: int,
    sma_window: int,
    vol_window: int,
    vol_target: float,
    vol_cap: float,
    use_trend: bool = True,
    alt_bond_col: int | None = None,
) -> np.ndarray:
    weights = np.zeros(prices.shape[1], dtype=float)
    asset = prices[:, index_col]
    level = rolling_mean(asset, index, sma_window)
    vol = realized_vol(returns[:, index_col], index, vol_window)
    if not math.isfinite(level) or not math.isfinite(vol) or vol <= 0:
        return weights
    risk_on = True if not use_trend else bool(float(asset[index]) > level)
    sleeve = _sleeve_column(prices, index, bond_col, alt_bond_col)
    if not risk_on:
        if sleeve is not None:
            weights[sleeve] = 1.0
        return weights
    risky = min(float(vol_cap), float(vol_target) / vol)
    weights[index_col] = risky
    if risky < 1.0 and sleeve is not None:
        weights[sleeve] = 1.0 - risky
    return weights


def binary_allocation(
    prices: np.ndarray, index: int, index_col: int, bond_col: int, hold_index: bool
) -> np.ndarray:
    weights = np.zeros(prices.shape[1], dtype=float)
    if hold_index and _tradable(prices, index_col, index):
        weights[index_col] = 1.0
        return weights
    if _tradable(prices, bond_col, index):
        weights[bond_col] = 1.0
    return weights


def mix_weights(
    prices: np.ndarray, index: int, index_col: int, bond_col: int, index_weight: float
) -> np.ndarray:
    weights = np.zeros(prices.shape[1], dtype=float)
    if not _tradable(prices, index_col, index):
        return weights
    risky = float(index_weight)
    weights[index_col] = risky
    bond_weight = 1.0 - risky
    if bond_weight > 0 and _tradable(prices, bond_col, index):
        weights[bond_col] = bond_weight
    return weights


def persistence_holds_index(prices: np.ndarray, index: int, column: int, horizon: int) -> bool:
    change = trailing_return(prices[:, column], index, horizon)
    return bool(math.isfinite(change) and change > 0)


def _sleeve_column(
    prices: np.ndarray, index: int, bond_col: int, alt_bond_col: int | None
) -> int | None:
    if _tradable(prices, bond_col, index):
        return bond_col
    if alt_bond_col is not None and _tradable(prices, alt_bond_col, index):
        return alt_bond_col
    return None


def _tradable(prices: np.ndarray, column: int, index: int) -> bool:
    if index < 1:
        return False
    current = float(prices[index, column])
    previous = float(prices[index - 1, column])
    return math.isfinite(current) and math.isfinite(previous) and (current > 0) and (previous > 0)
