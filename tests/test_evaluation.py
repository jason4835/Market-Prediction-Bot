from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.backtest import one_way_turnover, simulate
from src.evaluation.config import EvalConfig
from src.evaluation.metrics import equity_from_returns, max_drawdown, performance
from src.evaluation.model import features_at, forward_excess
from src.evaluation.panel import PricePanel, simple_returns
from src.evaluation.signals import tvtrend_weights
from src.evaluation.study import run_study


def _days(count: int, start: dt.date = dt.date(2010, 1, 4)) -> list[dt.date]:
    cursor = start
    found: list[dt.date] = []
    while len(found) < count:
        if cursor.weekday() < 5:
            found.append(cursor)
        cursor += dt.timedelta(days=1)
    return found


def _panel(count: int = 1000, seed: int = 7) -> PricePanel:
    rng = np.random.default_rng(seed)
    shock = rng.normal(0.0003, 0.012, size=(count, 3))
    prices = 100.0 * np.exp(np.cumsum(shock, axis=0))
    return PricePanel(np.array(_days(count), dtype=object), ("QQQ", "SPY", "IEF"), prices)


def _config(panel: PricePanel) -> EvalConfig:
    dates = [panel.date_at(i) for i in range(panel.length)]
    return EvalConfig(
        index="QQQ",
        bond="IEF",
        benchmark="SPY",
        cash_proxy="IEF",
        yield_symbol="IRX",
        train_start=dates[0],
        val_start=dates[450],
        test_start=dates[700],
        commission_bps=5.0,
        slippage_bps=2.0,
        borrow_spread=0.01,
        sma_windows=(20, 40),
        vol_targets=(0.15,),
        vol_caps=(1.0, 2.0),
        vol_window=10,
        rebalance_every=5,
        alphas=(1.0, 10.0),
        horizon=5,
        min_train_samples=15,
        refit_every=4,
        random_seed=0,
        random_paths=4,
        price_dir=Path("data/prices"),
        figure_dir=Path("docs/figures"),
        results_path=Path("docs/results.json"),
    )


def test_turnover_counts_one_way_notional() -> None:
    assert one_way_turnover(np.zeros(1), 1.0, np.array([1.0]), 0.0) == pytest.approx(1.0)
    assert one_way_turnover(np.zeros(1), 1.0, np.array([2.0]), -1.0) == pytest.approx(2.0)


def test_position_for_a_return_uses_the_prior_close() -> None:
    count = 30
    dates = _days(count)
    returns = np.zeros((count, 1))
    returns[:, 0] = 0.01
    targets = np.zeros((count, 1))
    for index in range(count):
        targets[index, 0] = 1.0 if index % 2 == 0 else 0.25
    mask = np.ones(count, dtype=bool)
    rf = np.zeros(count)
    first, last = (8, 20)
    path = simulate(dates, returns, rf, targets, mask, first, last, 0.0, 0.0)
    for offset, index in enumerate(range(first, last + 1)):
        assert path.decision_index[offset] == index - 1
        assert path.weight_used[offset, 0] == pytest.approx(float(targets[index - 1, 0]))
        assert path.daily_returns[offset] == pytest.approx(0.01 * float(targets[index - 1, 0]))


def test_later_prices_do_not_change_earlier_pnl() -> None:
    count = 40
    dates = _days(count)
    base = np.full((count, 1), 0.002)
    changed = base.copy()
    changed[25:] = 0.2
    targets = np.ones((count, 1))
    mask = np.zeros(count, dtype=bool)
    rf = np.zeros(count)
    original = simulate(dates, base, rf, targets, mask, 5, 20, 0.0, 0.0)
    mutated = simulate(dates, changed, rf, targets, mask, 5, 20, 0.0, 0.0)
    assert original.daily_returns == pytest.approx(mutated.daily_returns)


def test_costs_and_financing_reduce_wealth() -> None:
    count = 15
    dates = _days(count)
    returns = np.zeros((count, 1))
    targets = np.ones((count, 1))
    mask = np.zeros(count, dtype=bool)
    rf = np.zeros(count)
    costly = simulate(dates, returns, rf, targets, mask, 2, 6, 0.01, 0.0)
    assert costly.equity[-1] < 1.0
    leveraged = np.full((count, 1), 2.0)
    rates = np.full(count, 0.001)
    financed = simulate(dates, returns, rates, leveraged, mask, 2, 6, 0.0, 0.0)
    assert financed.equity[-1] < 1.0


def test_signal_and_features_ignore_future_prices() -> None:
    count = 400
    trend = np.linspace(80.0, 180.0, count)
    prices = np.column_stack([trend, trend * 0.9, np.linspace(90.0, 110.0, count)])
    returns = simple_returns(prices)
    point = 320
    original_signal = tvtrend_weights(prices, returns, point, 0, 2, 30, 10, 0.15, 1.5, True)
    original_features = features_at(prices, returns, np.zeros(count), point, 0, 1, 2)
    shifted = prices.copy()
    shifted[point + 1 :] *= 4.0
    shifted_returns = simple_returns(shifted)
    assert tvtrend_weights(
        shifted, shifted_returns, point, 0, 2, 30, 10, 0.15, 1.5, True
    ) == pytest.approx(original_signal)
    assert features_at(shifted, shifted_returns, np.zeros(count), point, 0, 1, 2) == pytest.approx(
        original_features
    )
    shocked = prices.copy()
    shocked[point, 0] *= 0.5
    shocked_returns = simple_returns(shocked)
    assert original_signal[0] > 0
    assert tvtrend_weights(shocked, shocked_returns, point, 0, 2, 30, 10, 0.15, 1.5, True)[
        0
    ] == pytest.approx(0.0)


def test_label_stops_at_the_horizon() -> None:
    returns = np.zeros(12)
    returns[4] = 0.05
    returns[9] = 0.4
    rf = np.zeros(12)
    base = forward_excess(returns, rf, 3, 5)
    changed = returns.copy()
    changed[10] = -0.3
    assert forward_excess(changed, rf, 3, 5) == pytest.approx(base)
    leaked = returns.copy()
    leaked[4] = -0.02
    assert forward_excess(leaked, rf, 3, 5) != pytest.approx(base)


def test_parameter_selection_does_not_read_the_test_window() -> None:
    panel = _panel()
    config = _config(panel)
    rf = np.full(panel.length, 0.0001)
    yield_pct = np.full(panel.length, 2.0)
    original = run_study(panel, rf, yield_pct, config, {"QQQ": "synthetic"}, "flat")
    corrupted = PricePanel(panel.dates, panel.tickers, panel.prices.copy())
    cut = panel.index_on_or_after(config.test_start)
    corrupted.prices[cut:] *= np.linspace(1.0, 8.0, panel.length - cut)[:, None]

    def signature(result: dict[str, object]) -> list[tuple[object, ...]]:
        grid = result["grid"]
        assert isinstance(grid, list)
        return [
            (
                row["sma_window"],
                row["vol_cap"],
                round(float(row["validation_excess_sharpe"]), 8),
            )
            for row in grid
        ]

    mutated = run_study(corrupted, rf, yield_pct, config, {"QQQ": "synthetic"}, "flat")
    assert signature(original) == signature(mutated)
    assert original["selected_params"] == mutated["selected_params"]
    forecast = original["forecast"]
    assert isinstance(forecast, dict)
    assert float(forecast["mae"]) < 1.0


def test_app_tvtrend_uses_the_research_signal() -> None:
    count = 420
    dates = _days(count)
    trend = np.linspace(60.0, 160.0, count)
    prices = np.column_stack(
        [
            trend,
            trend * 0.85,
            np.linspace(90.0, 105.0, count),
            np.linspace(100.0, 103.0, count),
        ]
    )
    stamps = [
        int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp()) for day in dates
    ]
    from src.quant.backtest import run_backtest
    from src.quant.data import PricePanel as QuantPanel
    from src.quant.strategy import StrategyParams, target_weights

    panel = QuantPanel(stamps, ["QQQ", "SPY", "IEF", "BIL"], prices)
    params = StrategyParams()
    point = 260
    weights = tvtrend_weights(
        prices,
        simple_returns(prices),
        point,
        0,
        2,
        params.sma_window,
        params.tv_vol_window,
        params.vol_target,
        params.vol_cap,
        True,
    )
    applied = target_weights(panel, point, params)
    assert applied.get("QQQ", 0.0) == pytest.approx(float(weights[0]))
    assert applied.get("IEF", 0.0) == pytest.approx(float(weights[2]))
    result = run_backtest(panel, params)
    assert "error" not in result
    assert result["n_days"] > 100
    assert result["full"]["max_drawdown"] <= 0.0


def test_performance_matches_hand_calculation() -> None:
    returns = np.array([0.02, 0.0])
    rf = np.zeros(2)
    stats = performance(returns, rf)
    deviation = float(np.std(returns, ddof=1))
    assert stats["excess_sharpe"] == pytest.approx(
        float(returns.mean()) / deviation * np.sqrt(252.0)
    )
    curve = equity_from_returns(np.array([-0.5, 0.1]))
    assert max_drawdown(curve) == pytest.approx(-0.5)
    flat = performance(np.array([0.01, -0.02, 0.01]), np.zeros(3))
    assert flat["excess_sharpe"] == pytest.approx(0.0)
    assert flat["max_drawdown"] == pytest.approx(0.9898 / 1.01 - 1.0)
