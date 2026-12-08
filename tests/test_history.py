from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from src.evaluation.config import EvalConfig
from src.evaluation.history import FOLDS, SUBPERIODS, run_history
from src.evaluation.panel import PricePanel


def _days(count: int, start: dt.date = dt.date(2010, 1, 4)) -> list[dt.date]:
    cursor = start
    found: list[dt.date] = []
    while len(found) < count:
        if cursor.weekday() < 5:
            found.append(cursor)
        cursor += dt.timedelta(days=1)
    return found


def _config(dates: list[dt.date]) -> EvalConfig:
    return EvalConfig(
        index="QQQ",
        bond="IEF",
        benchmark="SPY",
        cash_proxy="IEF",
        yield_symbol="IRX",
        train_start=dates[0],
        val_start=dates[200],
        test_start=dates[400],
        commission_bps=5.0,
        slippage_bps=2.0,
        borrow_spread=0.01,
        sma_windows=(20, 40),
        vol_targets=(0.15,),
        vol_caps=(1.0,),
        vol_window=10,
        rebalance_every=5,
        alphas=(1.0,),
        horizon=5,
        min_train_samples=15,
        refit_every=4,
        random_seed=0,
        random_paths=2,
        price_dir=Path("data/prices"),
        figure_dir=Path("docs/figures"),
        results_path=Path("docs/results.json"),
        bootstrap_reps=20,
        spa_reps=20,
        cscv_slices=4,
        history_start=dates[0],
        proxy_select_start=dates[40],
        proxy_select_end=dates[250],
    )


def test_pre_specified_windows_include_both_crashes() -> None:
    names = [row[0] for row in SUBPERIODS]
    assert "2000-2002" in names
    assert "2007-2009" in names
    assert FOLDS[1][0] == dt.date(2008, 1, 1)
    starts = [start for start, _end in FOLDS]
    assert starts == sorted(starts)


def test_walk_forward_selection_ignores_prices_after_the_fold() -> None:
    count = 900
    dates = _days(count)
    rng = np.random.default_rng(4)
    shock = rng.normal(0.0004, 0.01, size=(count, 3))
    prices = 100.0 * np.exp(np.cumsum(shock, axis=0))
    panel = PricePanel(np.array(dates, dtype=object), ("QQQ", "SPY", "IEF"), prices)
    config = _config(dates)
    rf = np.full(panel.length, 0.0001)
    folds = ((dates[420], dates[650]), (dates[650], None))
    original = run_history(panel, rf, config, _params(), folds=folds, subperiods=())
    corrupted = PricePanel(panel.dates, panel.tickers, panel.prices.copy())
    corrupted.prices[700:] *= np.linspace(1.0, 4.0, count - 700)[:, None]
    mutated = run_history(corrupted, rf, config, _params(), folds=folds, subperiods=())
    first = original["walk_forward"]["folds"][0]
    assert first["params"] == mutated["walk_forward"]["folds"][0]["params"]
    assert (
        first["selection_excess_sharpe"]
        == mutated["walk_forward"]["folds"][0]["selection_excess_sharpe"]
    )


def test_proxy_selection_stops_before_the_locked_test() -> None:
    count = 700
    dates = _days(count, dt.date(1994, 1, 3))
    rng = np.random.default_rng(5)
    shock = rng.normal(0.0003, 0.01, size=(count, 3))
    prices = 80.0 * np.exp(np.cumsum(shock, axis=0))
    traded = PricePanel(np.array(dates, dtype=object), ("QQQ", "SPY", "IEF"), prices)
    proxy_prices = prices[:, :2].copy()
    proxy = PricePanel(traded.dates, ("^NDX", "VFITX"), proxy_prices)
    config = _config(dates)
    rf = np.full(count, 0.0001)
    folds = ((dates[500], None),)
    original = run_history(
        traded,
        rf,
        config,
        _params(),
        proxy_panel=proxy,
        proxy_rf=rf,
        folds=folds,
        subperiods=(),
    )
    leaked = PricePanel(proxy.dates, proxy.tickers, proxy.prices.copy())
    leaked.prices[300:] *= 5.0
    mutated = run_history(
        traded,
        rf,
        config,
        _params(),
        proxy_panel=leaked,
        proxy_rf=rf,
        folds=folds,
        subperiods=(),
    )
    assert original["proxy_lock"]["params"] == mutated["proxy_lock"]["params"]
    assert original["proxy_lock"]["selection"] == mutated["proxy_lock"]["selection"]


def _params() -> dict[str, float]:
    return {"sma_window": 20.0, "vol_target": 0.15, "vol_cap": 1.0, "vol_window": 10.0}
