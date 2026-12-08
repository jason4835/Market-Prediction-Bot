from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np

from src.evaluation.config import EvalConfig
from src.evaluation.metrics import performance
from src.evaluation.signals import realized_vol, trailing_return
from src.evaluation.stats import (
    bootstrap_books,
    cscv_pbo,
    deflated_sharpe_report,
    mean_pairwise_correlation,
    newey_west_lags,
    ols_hac,
    probabilistic_sharpe,
    regression_row,
    return_moments,
    spa_test,
)

REGIME_ORDER = (
    "bull",
    "bear",
    "low_vol",
    "high_vol",
    "bull_low_vol",
    "bull_high_vol",
    "bear_low_vol",
    "bear_high_vol",
)


def build_inference(
    config: EvalConfig,
    index_prices: np.ndarray,
    index_returns: np.ndarray,
    bond_returns: np.ndarray,
    validation_returns: np.ndarray,
    validation_rf: np.ndarray,
    test_trial_returns: np.ndarray,
    selected_column: int,
    val_first: int,
    test_first: int,
    books: dict[str, tuple[np.ndarray, np.ndarray]],
    qqq_validation: np.ndarray,
    qqq_test: np.ndarray,
    strategy_returns: np.ndarray,
    strategy_rf: np.ndarray,
    strategy_index_weight: np.ndarray,
) -> dict[str, Any]:
    val_excess = validation_returns - validation_rf[:, None]
    selected_excess = val_excess[:, selected_column]
    search = deflated_sharpe_report(selected_excess, val_excess, int(val_excess.shape[1]))
    search["mean_pairwise_correlation"] = mean_pairwise_correlation(val_excess)
    pbo = cscv_pbo(val_excess, config.cscv_slices)
    validation_gap = validation_returns - qqq_validation[:, None]
    test_gap = test_trial_returns - qqq_test[:, None]
    validation_spa = spa_test(
        validation_gap, float(config.bootstrap_block), config.spa_reps, config.random_seed
    )
    test_spa = spa_test(
        test_gap, float(config.bootstrap_block), config.spa_reps, config.random_seed + 1
    )
    test_excess = strategy_returns - strategy_rf
    test_moments = return_moments(test_excess)
    n_test = int(test_moments["n"])
    uncertainty = bootstrap_books(
        books,
        "buy_hold_index",
        float(config.bootstrap_block),
        config.bootstrap_reps,
        config.random_seed,
    )
    regimes = _regimes(
        index_prices,
        index_returns,
        val_first,
        int(validation_returns.shape[0]),
        test_first,
        strategy_returns,
        strategy_rf,
        qqq_test,
        strategy_index_weight,
        config.vol_window,
    )
    factors = _factors(
        index_prices,
        index_returns,
        bond_returns,
        test_first,
        strategy_returns,
        strategy_rf,
    )
    return {
        "deflated_sharpe": search,
        "test_sharpe": {
            "sr": test_moments["sr"],
            "sr_annual": test_moments["sr"] * math.sqrt(252.0),
            "skew": test_moments["skew"],
            "kurtosis": test_moments["kurtosis"],
            "n": float(n_test),
            "psr_vs_zero": probabilistic_sharpe(
                test_moments["sr"], 0.0, n_test, test_moments["skew"], test_moments["kurtosis"]
            ),
            "psr_vs_selection_hurdle": probabilistic_sharpe(
                test_moments["sr"],
                float(search["sr0"]),
                n_test,
                test_moments["skew"],
                test_moments["kurtosis"],
            ),
        },
        "pbo": pbo,
        "spa": {"validation": validation_spa, "test": test_spa},
        "bootstrap": uncertainty,
        "regimes": regimes,
        "factors": factors,
    }


def _regimes(
    index_prices: np.ndarray,
    index_returns: np.ndarray,
    val_first: int,
    val_count: int,
    test_first: int,
    strategy_returns: np.ndarray,
    strategy_rf: np.ndarray,
    qqq_returns: np.ndarray,
    index_weight: np.ndarray,
    vol_window: int,
) -> dict[str, Any]:
    val_vols = [
        realized_vol(index_returns, val_first + offset - 1, vol_window)
        for offset in range(val_count)
    ]
    finite_vols = [value for value in val_vols if math.isfinite(value)]
    cutoff = float(np.median(np.asarray(finite_vols))) if finite_vols else float("nan")
    n_obs = strategy_returns.shape[0]
    labels = {
        "bull": np.zeros(n_obs, dtype=bool),
        "bear": np.zeros(n_obs, dtype=bool),
        "high_vol": np.zeros(n_obs, dtype=bool),
        "low_vol": np.zeros(n_obs, dtype=bool),
    }
    known = np.zeros(n_obs, dtype=bool)
    for offset in range(n_obs):
        loc = test_first + offset
        trend = trailing_return(index_prices, loc - 1, 252)
        vol = realized_vol(index_returns, loc - 1, vol_window)
        if not math.isfinite(trend) or not math.isfinite(vol) or not math.isfinite(cutoff):
            continue
        known[offset] = True
        labels["bull"][offset] = trend >= 0.0
        labels["bear"][offset] = trend < 0.0
        labels["high_vol"][offset] = vol >= cutoff
        labels["low_vol"][offset] = vol < cutoff
    masks = {
        "bull": known & labels["bull"],
        "bear": known & labels["bear"],
        "low_vol": known & labels["low_vol"],
        "high_vol": known & labels["high_vol"],
        "bull_low_vol": known & labels["bull"] & labels["low_vol"],
        "bull_high_vol": known & labels["bull"] & labels["high_vol"],
        "bear_low_vol": known & labels["bear"] & labels["low_vol"],
        "bear_high_vol": known & labels["bear"] & labels["high_vol"],
    }
    rows = []
    for name in REGIME_ORDER:
        mask = masks[name]
        rows.append(
            {
                "name": name,
                "n_days": int(mask.sum()),
                "strategy": _masked_performance(strategy_returns, strategy_rf, mask),
                "qqq": _masked_performance(qqq_returns, strategy_rf, mask),
                "strategy_mean_excess_annual": _mean_excess_annual(
                    strategy_returns, strategy_rf, mask
                ),
                "qqq_mean_excess_annual": _mean_excess_annual(qqq_returns, strategy_rf, mask),
                "mean_index_weight": float(index_weight[mask].mean()) if mask.any() else 0.0,
            }
        )
    return {"vol_cutoff": cutoff, "vol_window": vol_window, "trend_window": 252, "rows": rows}


def _mean_excess_annual(returns: np.ndarray, rf: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) == 0:
        return 0.0
    excess = returns[mask] - rf[mask]
    return float(excess.mean() * 252.0)


def _masked_performance(returns: np.ndarray, rf: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if int(mask.sum()) == 0:
        return performance(np.zeros(0), np.zeros(0))
    return performance(returns[mask], rf[mask])


def _factors(
    index_prices: np.ndarray,
    index_returns: np.ndarray,
    bond_returns: np.ndarray,
    test_first: int,
    strategy_returns: np.ndarray,
    strategy_rf: np.ndarray,
) -> dict[str, Any]:
    n_obs = strategy_returns.shape[0]
    market = np.full(n_obs, np.nan)
    bond = np.full(n_obs, np.nan)
    overlay = np.full(n_obs, np.nan)
    for offset in range(n_obs):
        loc = test_first + offset
        if loc >= index_returns.shape[0] or not math.isfinite(index_returns[loc]):
            continue
        market[offset] = float(index_returns[loc] - strategy_rf[offset])
        if math.isfinite(bond_returns[loc]):
            bond[offset] = float(bond_returns[loc] - strategy_rf[offset])
        end_i = loc - 1 - 21
        start_i = end_i - 252
        if start_i < 0:
            continue
        end_px = float(index_prices[end_i])
        start_px = float(index_prices[start_i])
        if not math.isfinite(end_px) or not math.isfinite(start_px) or start_px <= 0.0:
            continue
        active = end_px / start_px - 1.0 > 0.0
        overlay[offset] = (market[offset] if active else 0.0) - market[offset]
    y = strategy_returns - strategy_rf
    valid = np.isfinite(y) & np.isfinite(market) & np.isfinite(bond) & np.isfinite(overlay)
    y = y[valid]
    market = market[valid]
    bond = bond[valid]
    overlay = overlay[valid]
    if y.size < 10 or float(np.std(market)) <= 1e-12:
        return {"n": int(y.size)}
    lags = newey_west_lags(int(y.size))
    ones = np.ones(y.size)
    momentum_varies = float(np.std(overlay)) > 1e-12
    bond_varies = float(np.std(bond)) > 1e-12
    capm = ols_hac(y, np.column_stack([ones, market]), lags)
    if momentum_varies:
        timed = ols_hac(y, np.column_stack([ones, market, overlay]), lags)
        timed_names = ["qqq", "momentum"]
    else:
        timed = capm
        timed_names = ["qqq"]
    hedged_columns = [ones, market]
    hedged_names = ["qqq"]
    if bond_varies:
        hedged_columns.append(bond)
        hedged_names.append("bond")
    if momentum_varies:
        hedged_columns.append(overlay)
        hedged_names.append("momentum")
    hedged = ols_hac(y, np.column_stack(hedged_columns), lags)
    return {
        "momentum": "12-month return skipping the most recent 21 sessions, long or flat QQQ, minus QQQ",
        "momentum_varies": momentum_varies,
        "capm": regression_row(capm, ["qqq"]),
        "qqq_momentum": regression_row(timed, timed_names),
        "qqq_bond_momentum": regression_row(hedged, hedged_names),
    }


def slice_performance(
    path_returns: np.ndarray,
    path_rf: np.ndarray,
    path_dates: list[dt.date],
    start: dt.date,
    end: dt.date | None,
) -> dict[str, float]:
    keep = [
        index for index, day in enumerate(path_dates) if day >= start and (end is None or day < end)
    ]
    if not keep:
        return performance(np.zeros(0), np.zeros(0))
    chosen = np.asarray(keep, dtype=int)
    return performance(path_returns[chosen], path_rf[chosen])
