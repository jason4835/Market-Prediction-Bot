from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np

from src.evaluation.backtest import rebalance_mask, simulate
from src.evaluation.config import EvalConfig
from src.evaluation.inference import slice_performance
from src.evaluation.metrics import performance
from src.evaluation.panel import PricePanel, simple_returns
from src.evaluation.signals import realized_vol, rolling_mean, tvtrend_weights
from src.evaluation.stats import bootstrap_books
from src.evaluation.study import (
    _aligned_window,
    _constant_path,
    _curve_payload,
    _rank_key,
    _returns_of,
    _rule_path,
)

SUBPERIODS: tuple[tuple[str, dt.date, dt.date | None, str], ...] = (
    ("2000-2002", dt.date(2000, 1, 1), dt.date(2003, 1, 1), "prior"),
    ("2003-2006", dt.date(2003, 1, 1), dt.date(2007, 1, 1), "prior"),
    ("2007-2009", dt.date(2007, 1, 1), dt.date(2010, 1, 1), "prior"),
    ("2010-2011", dt.date(2010, 1, 1), dt.date(2012, 1, 1), "prior"),
    ("2012-2015", dt.date(2012, 1, 1), dt.date(2016, 1, 1), "selection"),
    ("2016-2026", dt.date(2016, 1, 1), None, "test"),
)

FOLDS: tuple[tuple[dt.date, dt.date | None], ...] = (
    (dt.date(2004, 1, 1), dt.date(2008, 1, 1)),
    (dt.date(2008, 1, 1), dt.date(2012, 1, 1)),
    (dt.date(2012, 1, 1), dt.date(2016, 1, 1)),
    (dt.date(2016, 1, 1), dt.date(2020, 1, 1)),
    (dt.date(2020, 1, 1), dt.date(2024, 1, 1)),
    (dt.date(2024, 1, 1), None),
)


def select_params(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    first: int,
    last: int,
    alt_bond_col: int | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    for sma_window in config.sma_windows:
        for vol_target in config.vol_targets:
            for vol_cap in config.vol_caps:
                params = {
                    "sma_window": float(sma_window),
                    "vol_target": float(vol_target),
                    "vol_cap": float(vol_cap),
                    "vol_window": float(config.vol_window),
                }
                stats = performance(
                    *_returns_of(
                        _rule_path(
                            panel,
                            returns,
                            rf,
                            dates,
                            mask,
                            config,
                            index_col,
                            bond_col,
                            params,
                            first,
                            last,
                            True,
                            config.cost_rate,
                            alt_bond_col,
                        )
                    )
                )
                rows.append(
                    {
                        "sma_window": sma_window,
                        "vol_target": vol_target,
                        "vol_cap": vol_cap,
                        "validation": stats,
                    }
                )
    winner = sorted(rows, key=_rank_key)[0]
    validation = winner["validation"]
    assert isinstance(validation, dict)
    chosen = {
        "sma_window": float(winner["sma_window"]),
        "vol_target": float(winner["vol_target"]),
        "vol_cap": float(winner["vol_cap"]),
        "vol_window": float(config.vol_window),
    }
    return chosen, {key: float(value) for key, value in validation.items()}


def run_history(
    panel: PricePanel,
    rf: np.ndarray,
    config: EvalConfig,
    selected_params: dict[str, float],
    bond_proxy: np.ndarray | None = None,
    proxy_panel: PricePanel | None = None,
    proxy_rf: np.ndarray | None = None,
    subperiods: tuple[tuple[str, dt.date, dt.date | None, str], ...] | None = None,
    folds: tuple[tuple[dt.date, dt.date | None], ...] | None = None,
) -> dict[str, Any]:
    extended, alt_col = _extend(panel, bond_proxy, config.proxy_bond)
    returns = simple_returns(extended.prices)
    dates = [extended.date_at(index) for index in range(extended.length)]
    mask = rebalance_mask(extended.length, config.rebalance_every, config.vol_window)
    index_col = extended.tickers.index(config.index)
    bond_col = extended.tickers.index(config.bond)
    benchmark_col = extended.tickers.index(config.benchmark)
    periods = subperiods if subperiods is not None else SUBPERIODS
    fold_spec = folds if folds is not None else FOLDS
    frozen = _book(
        extended,
        returns,
        rf,
        dates,
        mask,
        config,
        index_col,
        bond_col,
        benchmark_col,
        alt_col,
        selected_params,
        config.history_start,
        periods,
        "prior",
    )
    proxy_lock = _proxy_lock(
        extended,
        returns,
        rf,
        dates,
        mask,
        config,
        index_col,
        bond_col,
        benchmark_col,
        alt_col,
        proxy_panel,
        proxy_rf,
        periods,
    )
    walk = _walk_forward(
        extended,
        returns,
        rf,
        dates,
        mask,
        config,
        index_col,
        bond_col,
        benchmark_col,
        alt_col,
        config.history_start,
        fold_spec,
    )
    return {
        "bond_proxy": config.proxy_bond if alt_col is not None else None,
        "frozen_rule": frozen,
        "proxy_lock": proxy_lock,
        "walk_forward": walk,
    }


def _extend(
    panel: PricePanel, bond_proxy: np.ndarray | None, name: str
) -> tuple[PricePanel, int | None]:
    if bond_proxy is None:
        return panel, None
    prices = np.column_stack([panel.prices, np.asarray(bond_proxy, dtype=float)])
    return PricePanel(panel.dates, panel.tickers + (name,), prices), prices.shape[1] - 1


def _book(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    benchmark_col: int,
    alt_col: int | None,
    params: dict[str, float],
    history_start: dt.date,
    periods: tuple[tuple[str, dt.date, dt.date | None, str], ...],
    early_role: str,
) -> dict[str, Any]:
    first, last = _history_window(panel, returns, mask, index_col, config, history_start)
    strategy = _rule_path(
        panel,
        returns,
        rf,
        dates,
        mask,
        config,
        index_col,
        bond_col,
        params,
        first,
        last,
        True,
        config.cost_rate,
        alt_col,
    )
    qqq = _constant_path(
        panel, returns, rf, dates, config, index_col, bond_col, first, last, 1.0, 0.0
    )
    spy = _constant_path(
        panel, returns, rf, dates, config, benchmark_col, bond_col, first, last, 1.0, 0.0
    )
    rows = []
    for name, start, end, role in periods:
        strategy_stats = slice_performance(
            strategy.daily_returns, strategy.rf, strategy.dates, start, end
        )
        if strategy_stats["n_days"] <= 0:
            continue
        rows.append(
            {
                "name": name,
                "start": start.isoformat(),
                "end": None if end is None else end.isoformat(),
                "role": role if early_role == "prior" else "prospective",
                "strategy": strategy_stats,
                "qqq": slice_performance(qqq.daily_returns, qqq.rf, qqq.dates, start, end),
                "spy": slice_performance(spy.daily_returns, spy.rf, spy.dates, start, end),
            }
        )
    return {
        "params": params,
        "start": dates[first].isoformat(),
        "end": dates[last].isoformat(),
        "full": _with_turnover(strategy),
        "qqq": _with_turnover(qqq),
        "spy": _with_turnover(spy),
        "subperiods": rows,
        "uncertainty": _uncertainty(strategy, qqq, config, config.random_seed + 11),
        "curves": {
            "strategy": _curve_payload(dates, strategy),
            "qqq": _curve_payload(dates, qqq),
        },
    }


def _proxy_lock(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    benchmark_col: int,
    alt_col: int | None,
    proxy_panel: PricePanel | None,
    proxy_rf: np.ndarray | None,
    periods: tuple[tuple[str, dt.date, dt.date | None, str], ...],
) -> dict[str, Any] | None:
    if proxy_panel is None or proxy_rf is None:
        return None
    proxy_returns = simple_returns(proxy_panel.prices)
    proxy_dates = [proxy_panel.date_at(index) for index in range(proxy_panel.length)]
    proxy_mask = rebalance_mask(proxy_panel.length, config.rebalance_every, config.vol_window)
    stop = proxy_panel.index_on_or_after(config.proxy_select_end)
    if stop <= 1:
        return None
    try:
        sel_first, sel_last = _aligned_window(
            proxy_panel, proxy_mask, config.proxy_select_start, stop
        )
    except ValueError:
        return None
    params, validation = select_params(
        proxy_panel,
        proxy_returns,
        proxy_rf,
        proxy_dates,
        proxy_mask,
        config,
        0,
        1,
        sel_first,
        sel_last,
        None,
    )
    traded = _book(
        panel,
        returns,
        rf,
        dates,
        mask,
        config,
        index_col,
        bond_col,
        benchmark_col,
        alt_col,
        params,
        config.history_start,
        periods,
        "prospective",
    )
    traded["selection_start"] = proxy_dates[sel_first].isoformat()
    traded["selection_end"] = proxy_dates[sel_last].isoformat()
    traded["selection"] = validation
    traded["proxy_index"] = config.proxy_index
    traded["proxy_bond"] = config.proxy_bond
    return traded


def _walk_forward(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    benchmark_col: int,
    alt_col: int | None,
    history_start: dt.date,
    folds: tuple[tuple[dt.date, dt.date | None], ...],
) -> dict[str, Any]:
    prepared: list[dict[str, Any]] = []
    for start, end in folds:
        stop_index = None if end is None else panel.index_on_or_after(end)
        if stop_index == 0:
            continue
        try:
            test_first, test_last = _aligned_window(panel, mask, start, stop_index)
        except ValueError:
            continue
        try:
            sel_first, sel_last = _aligned_window(panel, mask, history_start, test_first)
        except ValueError:
            continue
        params, validation = select_params(
            panel,
            returns,
            rf,
            dates,
            mask,
            config,
            index_col,
            bond_col,
            sel_first,
            sel_last,
            alt_col,
        )
        prepared.append(
            {
                "test_first": test_first,
                "test_last": test_last,
                "selection_end": dates[sel_last].isoformat(),
                "params": params,
                "selection_excess_sharpe": validation["excess_sharpe"],
            }
        )
    if not prepared:
        return {"folds": [], "stitched": None, "qqq": None, "curves": None}
    span_first = int(prepared[0]["test_first"])
    span_last = int(prepared[-1]["test_last"])
    targets = np.zeros_like(panel.prices)
    for fold in prepared:
        params = fold["params"]
        assert isinstance(params, dict)
        decision_from = int(fold["test_first"]) - 1
        decision_to = int(fold["test_last"]) - 1
        for decision in range(decision_from, decision_to + 1):
            if decision == span_first - 1 or bool(mask[decision]):
                targets[decision] = _weights(
                    panel, returns, decision, index_col, bond_col, alt_col, params
                )
    strategy = simulate(
        dates,
        returns,
        rf,
        targets,
        mask,
        span_first,
        span_last,
        config.cost_rate,
        config.borrow_spread,
    )
    qqq = _constant_path(
        panel, returns, rf, dates, config, index_col, bond_col, span_first, span_last, 1.0, 0.0
    )
    fold_rows = []
    for index, fold in enumerate(prepared):
        start_day = dates[int(fold["test_first"])]
        if index + 1 < len(prepared):
            end_exclusive = dates[int(prepared[index + 1]["test_first"])]
        else:
            end_exclusive = dates[span_last] + dt.timedelta(days=1)
        end_day = dates[int(fold["test_last"])]
        fold_rows.append(
            {
                "start": start_day.isoformat(),
                "end": end_day.isoformat(),
                "selection_end": fold["selection_end"],
                "params": fold["params"],
                "selection_excess_sharpe": fold["selection_excess_sharpe"],
                "strategy": slice_performance(
                    strategy.daily_returns, strategy.rf, strategy.dates, start_day, end_exclusive
                ),
                "qqq": slice_performance(
                    qqq.daily_returns, qqq.rf, qqq.dates, start_day, end_exclusive
                ),
            }
        )
    return {
        "folds": fold_rows,
        "stitched": _with_turnover(strategy),
        "qqq": _with_turnover(qqq),
        "uncertainty": _uncertainty(strategy, qqq, config, config.random_seed + 17),
        "curves": {
            "strategy": _curve_payload(dates, strategy),
            "qqq": _curve_payload(dates, qqq),
        },
    }


def _history_window(
    panel: PricePanel,
    returns: np.ndarray,
    mask: np.ndarray,
    index_col: int,
    config: EvalConfig,
    history_start: dt.date,
) -> tuple[int, int]:
    ready = history_start
    longest = max(config.sma_windows)
    for index in range(panel.length):
        level = rolling_mean(panel.prices[:, index_col], index, longest)
        vol = realized_vol(returns[:, index_col], index, config.vol_window)
        if math_ready(level, vol):
            ready = max(history_start, panel.date_at(index))
            break
    return _aligned_window(panel, mask, ready, None)


def math_ready(level: float, vol: float) -> bool:
    return bool(np.isfinite(level) and np.isfinite(vol) and vol > 0.0)


def _weights(
    panel: PricePanel,
    returns: np.ndarray,
    index: int,
    index_col: int,
    bond_col: int,
    alt_col: int | None,
    params: dict[str, float],
) -> np.ndarray:
    return tvtrend_weights(
        panel.prices,
        returns,
        index,
        index_col,
        bond_col,
        int(params["sma_window"]),
        int(params["vol_window"]),
        float(params["vol_target"]),
        float(params["vol_cap"]),
        True,
        alt_col,
    )


def _uncertainty(strategy: Any, qqq: Any, config: EvalConfig, seed: int) -> dict[str, Any]:
    report = bootstrap_books(
        {
            "strategy": (strategy.daily_returns, strategy.rf),
            "qqq": (qqq.daily_returns, qqq.rf),
        },
        "qqq",
        float(config.bootstrap_block),
        config.bootstrap_reps,
        seed,
    )
    return {
        "sharpe_minus_qqq": report["sharpe_minus_benchmark"]["strategy"],
        "cagr_minus_qqq": report["cagr_minus_benchmark"]["strategy"],
        "drawdown_minus_qqq": report["drawdown_minus_benchmark"]["strategy"],
    }


def _with_turnover(path: Any) -> dict[str, float]:
    stats = performance(path.daily_returns, path.rf)
    stats["turnover_per_year"] = float(path.turnover_per_year)
    return stats
