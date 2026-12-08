from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np

from src.evaluation.backtest import (
    PathResult,
    rebalance_mask,
    simulate,
    simulate_next_open,
    split_open_close,
)
from src.evaluation.config import EvalConfig
from src.evaluation.inference import build_inference
from src.evaluation.metrics import forecast_scores, performance
from src.evaluation.model import (
    FEATURE_NAMES,
    SampleBook,
    build_samples,
    choose_alpha,
    forward_excess,
    predict_on_dates,
)
from src.evaluation.panel import PricePanel, simple_returns
from src.evaluation.signals import (
    binary_allocation,
    mix_weights,
    persistence_holds_index,
    tvtrend_weights,
)


def run_study(
    panel: PricePanel,
    rf: np.ndarray,
    yield_pct: np.ndarray,
    config: EvalConfig,
    sources: dict[str, str],
    rf_source: str,
    opens: np.ndarray | None = None,
) -> dict[str, Any]:
    if config.horizon != config.rebalance_every:
        raise ValueError("horizon and rebalance_every must match so labels line up with holdings")
    returns = simple_returns(panel.prices)
    dates = [panel.date_at(i) for i in range(panel.length)]
    index_col = panel.tickers.index(config.index)
    bond_col = panel.tickers.index(config.bond)
    benchmark_col = panel.tickers.index(config.benchmark)
    mask = rebalance_mask(panel.length, config.rebalance_every, config.vol_window)
    filled_yield = np.where(np.isfinite(yield_pct), yield_pct, 0.0)
    grid, scored = _score_grid(
        panel, returns, rf, dates, mask, config, index_col, bond_col, benchmark_col
    )
    selected = sorted(grid, key=_rank_key)[0]
    params: dict[str, float] = {
        "sma_window": float(selected["sma_window"]),
        "vol_target": float(selected["vol_target"]),
        "vol_cap": float(selected["vol_cap"]),
        "vol_window": float(config.vol_window),
    }
    test_first, test_last = _aligned_window(panel, mask, config.test_start, None)
    val_first, val_last = _aligned_window(panel, mask, config.val_start, test_first)
    strategies: dict[str, dict[str, float]] = {}
    paths: dict[str, PathResult] = {}

    def remember(name: str, path: PathResult) -> None:
        stats = performance(path.daily_returns, path.rf)
        stats["turnover_per_year"] = path.turnover_per_year
        strategies[name] = stats
        paths[name] = path

    remember(
        "tvtrend",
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
            test_first,
            test_last,
            True,
            config.cost_rate,
        ),
    )
    remember(
        "tvtrend_no_cost",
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
            test_first,
            test_last,
            True,
            0.0,
        ),
    )
    remember(
        "vol_target_no_trend",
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
            test_first,
            test_last,
            False,
            config.cost_rate,
        ),
    )
    remember(
        "buy_hold_index",
        _constant_path(
            panel,
            returns,
            rf,
            dates,
            config,
            index_col,
            bond_col,
            test_first,
            test_last,
            1.0,
            0.0,
        ),
    )
    remember(
        "buy_hold_benchmark",
        _constant_path(
            panel,
            returns,
            rf,
            dates,
            config,
            benchmark_col,
            bond_col,
            test_first,
            test_last,
            1.0,
            0.0,
        ),
    )
    remember(
        "sixty_forty",
        _mix_path(
            panel,
            returns,
            rf,
            dates,
            mask,
            config,
            index_col,
            bond_col,
            test_first,
            test_last,
            0.6,
        ),
    )
    remember(
        "persistence",
        _persistence_path(
            panel,
            returns,
            rf,
            dates,
            mask,
            config,
            index_col,
            bond_col,
            test_first,
            test_last,
        ),
    )
    random_paths = [
        _random_path(
            panel,
            returns,
            rf,
            dates,
            mask,
            config,
            index_col,
            bond_col,
            test_first,
            test_last,
            config.random_seed + seed,
        )
        for seed in range(config.random_paths)
    ]
    remember("random_seed0", random_paths[0])
    strategies["random_mean"] = _mean_stats(random_paths)
    book = build_samples(
        panel,
        returns,
        rf,
        filled_yield,
        mask,
        index_col,
        benchmark_col,
        bond_col,
        config.horizon,
    )
    panel_dates = dates
    alpha = choose_alpha(
        book,
        config.alphas,
        config.train_start,
        config.val_start,
        config.test_start,
        config.horizon,
        panel_dates,
    )
    chosen_alpha = alpha
    queries = _query_indices(mask, test_first - 1, test_last)
    walk_pred, coefs = predict_on_dates(
        panel,
        returns,
        filled_yield,
        book,
        queries,
        alpha,
        config.train_start,
        config.horizon,
        config.refit_every,
        config.min_train_samples,
        index_col,
        benchmark_col,
        bond_col,
        None,
    )
    frozen_cutoff = _previous_day(dates, config.test_start)
    frozen_pred, _frozen_coefs = predict_on_dates(
        panel,
        returns,
        filled_yield,
        book,
        queries,
        alpha,
        config.train_start,
        config.horizon,
        config.refit_every,
        config.min_train_samples,
        index_col,
        benchmark_col,
        bond_col,
        frozen_cutoff,
    )
    remember(
        "ridge_walk_forward",
        _forecast_path(
            panel,
            returns,
            rf,
            dates,
            mask,
            config,
            index_col,
            bond_col,
            test_first,
            test_last,
            walk_pred,
        ),
    )
    remember(
        "ridge_frozen",
        _forecast_path(
            panel,
            returns,
            rf,
            dates,
            mask,
            config,
            index_col,
            bond_col,
            test_first,
            test_last,
            frozen_pred,
        ),
    )
    forecast = _forecast_table(
        panel, returns, rf, book, walk_pred, config, index_col, test_first, test_last
    )
    importance = _importance(coefs)
    curves = {name: _curve_payload(dates, path) for name, path in paths.items()}
    curves["random_mean_equity"] = _mean_curve(dates, random_paths)
    drag = float(strategies["tvtrend_no_cost"]["cagr"]) - float(strategies["tvtrend"]["cagr"])
    inference = _inference(
        panel,
        returns,
        rf,
        dates,
        mask,
        config,
        index_col,
        bond_col,
        benchmark_col,
        grid,
        scored,
        params,
        paths,
        opens,
    )
    return {
        "protocol": {
            "train_start": config.train_start.isoformat(),
            "validation_start": config.val_start.isoformat(),
            "test_start": config.test_start.isoformat(),
            "test_end": dates[test_last].isoformat(),
            "validation_end": dates[val_last].isoformat(),
            "commission_bps": config.commission_bps,
            "slippage_bps": config.slippage_bps,
            "borrow_spread": config.borrow_spread,
            "rebalance_every": config.rebalance_every,
            "horizon": config.horizon,
            "selection_rule": "max validation excess sharpe, then shallower validation drawdown, then lower leverage cap, then lower vol target, then shorter moving average",
            "sharpe_definition": "mean(daily return minus lagged daily t-bill) / sample std of that excess, times sqrt(252)",
            "execution": "signal at close t, one-way cost on traded notional, position earns the close-to-close return from t to t+1",
        },
        "data": {
            "tickers": list(panel.tickers),
            "sources": sources,
            "rf_source": rf_source,
            "start": dates[0].isoformat(),
            "end": dates[-1].isoformat(),
            "rows": panel.length,
            "index": config.index,
            "bond": config.bond,
            "benchmark": config.benchmark,
        },
        "selected_params": params,
        "selected_alpha": chosen_alpha,
        "selected_validation": selected["validation"],
        "grid": [
            {
                "sma_window": row["sma_window"],
                "vol_target": row["vol_target"],
                "vol_cap": row["vol_cap"],
                "validation_excess_sharpe": row["validation"]["excess_sharpe"],
                "validation_cagr": row["validation"]["cagr"],
                "validation_max_drawdown": row["validation"]["max_drawdown"],
                "test_excess_sharpe": row["test"]["excess_sharpe"],
                "test_cagr": row["test"]["cagr"],
                "test_max_drawdown": row["test"]["max_drawdown"],
            }
            for row in sorted(grid, key=_rank_key)
        ],
        "test": strategies,
        "cost_drag_cagr": drag,
        "inference": inference,
        "forecast": forecast,
        "feature_names": list(FEATURE_NAMES),
        "feature_importance": importance,
        "curves": curves,
        "validation_rows": val_last - val_first + 1,
    }


def _rank_key(row: dict[str, Any]) -> tuple[float, float, float, float, int]:
    validation = row["validation"]
    assert isinstance(validation, dict)
    return (
        -float(validation["excess_sharpe"]),
        -float(validation["max_drawdown"]),
        float(row["vol_cap"]),
        float(row["vol_target"]),
        int(row["sma_window"]),
    )


def _aligned_window(
    panel: PricePanel, mask: np.ndarray, start: dt.date, stop_return: int | None
) -> tuple[int, int]:
    first = -1
    for index in range(1, panel.length):
        if panel.date_at(index) >= start and bool(mask[index - 1]):
            first = index
            break
    if first < 1:
        raise ValueError("price history does not cover the requested window")
    if stop_return is None:
        last = panel.length - 1
    else:
        last = stop_return - 1
    if last < first:
        raise ValueError("price history does not cover the requested window")
    return (first, last)


def _previous_day(dates: list[dt.date], day: dt.date) -> dt.date:
    prior = dates[0]
    for value in dates:
        if value >= day:
            break
        prior = value
    return prior


def _query_indices(mask: np.ndarray, entry: int, last_return: int) -> list[int]:
    indices = []
    if entry >= 0:
        indices.append(entry)
    for index in range(entry + 1, last_return):
        if bool(mask[index]):
            indices.append(index)
    return indices


def _score_grid(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    benchmark_col: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    del benchmark_col
    test_first, test_last = _aligned_window(panel, mask, config.test_start, None)
    val_first, val_last = _aligned_window(panel, mask, config.val_start, test_first)
    rows: list[dict[str, Any]] = []
    validation_columns: list[np.ndarray] = []
    test_columns: list[np.ndarray] = []
    validation_rf = rf
    test_rf = rf
    for sma_window in config.sma_windows:
        for vol_target in config.vol_targets:
            for vol_cap in config.vol_caps:
                params = {
                    "sma_window": sma_window,
                    "vol_target": vol_target,
                    "vol_cap": vol_cap,
                    "vol_window": config.vol_window,
                }
                validation_path = _rule_path(
                    panel,
                    returns,
                    rf,
                    dates,
                    mask,
                    config,
                    index_col,
                    bond_col,
                    params,
                    val_first,
                    val_last,
                    True,
                    config.cost_rate,
                )
                test_path = _rule_path(
                    panel,
                    returns,
                    rf,
                    dates,
                    mask,
                    config,
                    index_col,
                    bond_col,
                    params,
                    test_first,
                    test_last,
                    True,
                    config.cost_rate,
                )
                validation_columns.append(validation_path.daily_returns)
                test_columns.append(test_path.daily_returns)
                validation_rf = validation_path.rf
                test_rf = test_path.rf
                rows.append(
                    {
                        "sma_window": sma_window,
                        "vol_target": vol_target,
                        "vol_cap": vol_cap,
                        "validation": performance(
                            validation_path.daily_returns, validation_path.rf
                        ),
                        "test": performance(test_path.daily_returns, test_path.rf),
                    }
                )
    bundle = {
        "validation_returns": np.column_stack(validation_columns),
        "validation_rf": np.asarray(validation_rf, dtype=float),
        "test_returns": np.column_stack(test_columns),
        "test_rf": np.asarray(test_rf, dtype=float),
        "val_first": np.asarray([val_first]),
        "test_first": np.asarray([test_first]),
    }
    return rows, bundle


def _returns_of(path: PathResult) -> tuple[np.ndarray, np.ndarray]:
    return (path.daily_returns, path.rf)


def _rule_path(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    params: dict[str, float],
    first: int,
    last: int,
    use_trend: bool,
    cost_rate: float,
    alt_bond_col: int | None = None,
    gap: np.ndarray | None = None,
    intra: np.ndarray | None = None,
) -> PathResult:
    targets = np.zeros_like(panel.prices)
    entry = first - 1

    def at(index: int) -> np.ndarray:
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
            use_trend,
            alt_bond_col,
        )

    _fill_decision_targets(targets, mask, entry, last, at)
    if gap is not None and intra is not None:
        return simulate_next_open(
            dates, gap, intra, rf, targets, mask, first, last, cost_rate, config.borrow_spread
        )
    return simulate(dates, returns, rf, targets, mask, first, last, cost_rate, config.borrow_spread)


def _fill_decision_targets(
    targets: np.ndarray, mask: np.ndarray, entry: int, last: int, weight_at: object
) -> None:
    builder = weight_at
    assert callable(builder)
    targets[entry] = builder(entry)
    for index in range(entry + 1, last):
        if bool(mask[index]):
            targets[index] = builder(index)


def _constant_path(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    config: EvalConfig,
    asset_col: int,
    bond_col: int,
    first: int,
    last: int,
    asset_weight: float,
    bond_weight: float,
) -> PathResult:
    targets = np.zeros_like(panel.prices)
    entry = first - 1
    weights = np.zeros(panel.prices.shape[1], dtype=float)
    weights[asset_col] = asset_weight
    if bond_weight > 0:
        weights[bond_col] = bond_weight
    targets[entry] = weights
    mask = np.zeros(panel.length, dtype=bool)
    return simulate(
        dates,
        returns,
        rf,
        targets,
        mask,
        first,
        last,
        config.cost_rate,
        config.borrow_spread,
    )


def _mix_path(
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
    index_weight: float,
) -> PathResult:
    targets = np.zeros_like(panel.prices)
    entry = first - 1

    def at(index: int) -> np.ndarray:
        return mix_weights(panel.prices, index, index_col, bond_col, index_weight)

    _fill_decision_targets(targets, mask, entry, last, at)
    return simulate(
        dates,
        returns,
        rf,
        targets,
        mask,
        first,
        last,
        config.cost_rate,
        config.borrow_spread,
    )


def _persistence_path(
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
) -> PathResult:
    targets = np.zeros_like(panel.prices)
    entry = first - 1

    def at(index: int) -> np.ndarray:
        hold = persistence_holds_index(panel.prices, index, index_col, config.rebalance_every)
        return binary_allocation(panel.prices, index, index_col, bond_col, hold)

    _fill_decision_targets(targets, mask, entry, last, at)
    return simulate(
        dates,
        returns,
        rf,
        targets,
        mask,
        first,
        last,
        config.cost_rate,
        config.borrow_spread,
    )


def _random_path(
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
    seed: int,
) -> PathResult:
    rng = np.random.default_rng(seed)
    targets = np.zeros_like(panel.prices)
    entry = first - 1
    draws: dict[int, bool] = {}
    for index in range(panel.length):
        if index == entry or (index < last and bool(mask[index]) and (index > entry)):
            draws[index] = bool(rng.random() < 0.5)
    for index, hold in draws.items():
        targets[index] = binary_allocation(panel.prices, index, index_col, bond_col, hold)
    return simulate(
        dates,
        returns,
        rf,
        targets,
        mask,
        first,
        last,
        config.cost_rate,
        config.borrow_spread,
    )


def _forecast_path(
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
    predictions: dict[int, float],
) -> PathResult:
    targets = np.zeros_like(panel.prices)
    entry = first - 1

    def at(index: int) -> np.ndarray:
        predicted = predictions.get(index, float("nan"))
        hold = bool(math.isfinite(predicted) and predicted > 0.0)
        return binary_allocation(panel.prices, index, index_col, bond_col, hold)

    _fill_decision_targets(targets, mask, entry, last, at)
    return simulate(
        dates,
        returns,
        rf,
        targets,
        mask,
        first,
        last,
        config.cost_rate,
        config.borrow_spread,
    )


def _mean_stats(paths: list[PathResult]) -> dict[str, float]:
    rows = [performance(path.daily_returns, path.rf) for path in paths]
    keys = rows[0].keys()
    averaged = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    averaged["turnover_per_year"] = float(np.mean([path.turnover_per_year for path in paths]))
    return averaged


def _forecast_table(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    book: SampleBook,
    predictions: dict[int, float],
    config: EvalConfig,
    index_col: int,
    first: int,
    last: int,
) -> dict[str, object]:
    del book
    predicted: list[float] = []
    realized: list[float] = []
    persistence: list[float] = []
    points: list[dict[str, float | str]] = []
    for index, value in predictions.items():
        if index < first - 1 or index >= last:
            continue
        if index + config.horizon > last:
            continue
        label = forward_excess(returns[:, index_col], rf, index, config.horizon)
        previous = forward_excess(returns[:, index_col], rf, index - config.horizon, config.horizon)
        if not math.isfinite(label) or not math.isfinite(value) or (not math.isfinite(previous)):
            continue
        predicted.append(value)
        realized.append(label)
        persistence.append(previous)
        points.append(
            {
                "date": panel.date_at(index).isoformat(),
                "predicted": value,
                "realized": label,
            }
        )
    scores = forecast_scores(np.asarray(predicted), np.asarray(realized), np.asarray(persistence))
    scores_out: dict[str, object] = dict(scores)
    scores_out["points"] = points
    return scores_out


def _importance(coefs: np.ndarray) -> list[dict[str, float | str]]:
    if coefs.size == 0:
        return [
            {"name": name, "mean_coefficient": 0.0, "mean_absolute_coefficient": 0.0}
            for name in FEATURE_NAMES
        ]
    slopes = coefs[:, 1:]
    return [
        {
            "name": name,
            "mean_coefficient": float(slopes[:, column].mean()),
            "mean_absolute_coefficient": float(np.abs(slopes[:, column]).mean()),
        }
        for column, name in enumerate(FEATURE_NAMES)
    ]


def _curve_payload(dates: list[dt.date], path: PathResult) -> dict[str, object]:
    start_index = path.decision_index[0] if path.decision_index.size else 0
    curve_dates = [dates[int(start_index)].isoformat()] + [day.isoformat() for day in path.dates]
    return {"dates": curve_dates, "equity": [float(value) for value in path.equity]}


def _mean_curve(dates: list[dt.date], paths: list[PathResult]) -> dict[str, object]:
    equity = np.mean(np.vstack([path.equity for path in paths]), axis=0)
    return _curve_payload(dates, _with_equity(paths[0], equity))


_COST_BPS = (0.0, 1.0, 2.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0)
_BOOTSTRAP_BOOKS = (
    "tvtrend",
    "vol_target_no_trend",
    "buy_hold_index",
    "buy_hold_benchmark",
    "sixty_forty",
    "persistence",
    "ridge_walk_forward",
    "ridge_frozen",
)


def _inference(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    benchmark_col: int,
    grid: list[dict[str, Any]],
    scored: dict[str, np.ndarray],
    params: dict[str, float],
    paths: dict[str, PathResult],
    opens: np.ndarray | None,
) -> dict[str, Any]:
    selected_column = 0
    for index, row in enumerate(grid):
        if (
            float(row["sma_window"]) == float(params["sma_window"])
            and float(row["vol_target"]) == float(params["vol_target"])
            and float(row["vol_cap"]) == float(params["vol_cap"])
        ):
            selected_column = index
            break
    val_first = int(scored["val_first"][0])
    test_first = int(scored["test_first"][0])
    val_last = val_first + int(scored["validation_returns"].shape[0]) - 1
    qqq_val = _constant_path(
        panel,
        returns,
        rf,
        dates,
        config,
        index_col,
        bond_col,
        val_first,
        val_last,
        1.0,
        0.0,
    )
    if qqq_val.daily_returns.shape[0] != scored["validation_returns"].shape[0]:
        raise ValueError("validation windows are not aligned")
    if paths["buy_hold_index"].daily_returns.shape[0] != scored["test_returns"].shape[0]:
        raise ValueError("test windows are not aligned")
    books = {
        name: (paths[name].daily_returns, paths[name].rf)
        for name in _BOOTSTRAP_BOOKS
        if name in paths
    }
    strategy = paths["tvtrend"]
    report = build_inference(
        config,
        panel.prices[:, index_col],
        returns[:, index_col],
        returns[:, bond_col],
        scored["validation_returns"],
        scored["validation_rf"],
        scored["test_returns"],
        selected_column,
        val_first,
        test_first,
        books,
        qqq_val.daily_returns,
        paths["buy_hold_index"].daily_returns,
        strategy.daily_returns,
        strategy.rf,
        strategy.weight_used[:, index_col],
    )
    report["exposure"] = {
        "mean_index_weight": float(strategy.weight_used[:, index_col].mean()),
        "mean_bond_weight": float(strategy.weight_used[:, bond_col].mean()),
    }
    report["costs"] = _cost_curve(
        panel, returns, rf, dates, mask, config, index_col, bond_col, params, paths
    )
    report["next_open"] = _next_open(
        panel,
        returns,
        rf,
        dates,
        mask,
        config,
        index_col,
        bond_col,
        benchmark_col,
        params,
        paths,
        opens,
    )
    return report


def _cost_curve(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    params: dict[str, float],
    paths: dict[str, PathResult],
) -> list[dict[str, float]]:
    del paths
    test_first, test_last = _aligned_window(panel, mask, config.test_start, None)
    rows: list[dict[str, float]] = []
    for bps in _COST_BPS:
        rate = bps / 10000.0
        rule = _rule_path(
            panel,
            returns,
            rf,
            dates,
            mask,
            config,
            index_col,
            bond_col,
            params,
            test_first,
            test_last,
            True,
            rate,
        )
        qqq_path = _constant_path_at_cost(
            panel, returns, rf, dates, index_col, test_first, test_last, rate, config.borrow_spread
        )
        rule_stats = performance(rule.daily_returns, rule.rf)
        qqq_stats = performance(qqq_path.daily_returns, qqq_path.rf)
        rows.append(
            {
                "one_way_bps": float(bps),
                "rule_excess_sharpe": rule_stats["excess_sharpe"],
                "rule_cagr": rule_stats["cagr"],
                "rule_max_drawdown": rule_stats["max_drawdown"],
                "qqq_excess_sharpe": qqq_stats["excess_sharpe"],
                "qqq_cagr": qqq_stats["cagr"],
            }
        )
    return rows


def _constant_path_at_cost(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    asset_col: int,
    first: int,
    last: int,
    cost_rate: float,
    borrow_spread: float,
) -> PathResult:
    targets = np.zeros_like(panel.prices)
    weights = np.zeros(panel.prices.shape[1], dtype=float)
    weights[asset_col] = 1.0
    targets[first - 1] = weights
    return simulate(
        dates,
        returns,
        rf,
        targets,
        np.zeros(panel.length, dtype=bool),
        first,
        last,
        cost_rate,
        borrow_spread,
    )


def _next_open(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    dates: list[dt.date],
    mask: np.ndarray,
    config: EvalConfig,
    index_col: int,
    bond_col: int,
    benchmark_col: int,
    params: dict[str, float],
    paths: dict[str, PathResult],
    opens: np.ndarray | None,
) -> dict[str, Any] | None:
    del paths, benchmark_col
    if opens is None:
        return None
    gap, intra, _missing = split_open_close(panel.prices, opens)
    _, _, missing_index = split_open_close(
        panel.prices[:, index_col : index_col + 1], opens[:, index_col : index_col + 1]
    )
    _, _, missing_bond = split_open_close(
        panel.prices[:, bond_col : bond_col + 1], opens[:, bond_col : bond_col + 1]
    )
    test_first, test_last = _aligned_window(panel, mask, config.test_start, None)
    rule = _rule_path(
        panel,
        returns,
        rf,
        dates,
        mask,
        config,
        index_col,
        bond_col,
        params,
        test_first,
        test_last,
        True,
        config.cost_rate,
        None,
        gap,
        intra,
    )
    qqq = _open_constant(panel, dates, rf, gap, intra, index_col, test_first, test_last, config)
    return {
        "missing_index_opens": missing_index,
        "missing_bond_opens": missing_bond,
        "rule": _open_stats(rule),
        "qqq": _open_stats(qqq),
    }


def _open_constant(
    panel: PricePanel,
    dates: list[dt.date],
    rf: np.ndarray,
    gap: np.ndarray,
    intra: np.ndarray,
    asset_col: int,
    first: int,
    last: int,
    config: EvalConfig,
) -> PathResult:
    targets = np.zeros_like(panel.prices)
    weights = np.zeros(panel.prices.shape[1], dtype=float)
    weights[asset_col] = 1.0
    targets[first - 1] = weights
    return simulate_next_open(
        dates,
        gap,
        intra,
        rf,
        targets,
        np.zeros(panel.length, dtype=bool),
        first,
        last,
        config.cost_rate,
        config.borrow_spread,
    )


def _open_stats(path: PathResult) -> dict[str, float]:
    stats = performance(path.daily_returns, path.rf)
    stats["turnover_per_year"] = path.turnover_per_year
    return stats


def _with_equity(path: PathResult, equity: np.ndarray) -> PathResult:
    return PathResult(
        dates=path.dates,
        daily_returns=path.daily_returns,
        rf=path.rf,
        equity=equity,
        weight_used=path.weight_used,
        decision_index=path.decision_index,
        turnover_per_year=path.turnover_per_year,
    )
