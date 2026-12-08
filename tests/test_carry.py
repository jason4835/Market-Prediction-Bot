from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from src.carry.config import CarryConfig
from src.carry.metrics import excess_sharpe, negative_spells
from src.carry.panel import CarryPanel, load_panel
from src.carry.simulate import SimConfig, simulate, trailing_apr
from src.carry.study import run_study
from src.evaluation.metrics import equity_from_returns

EIGHT_H_MS = 8 * 60 * 60 * 1000
PERIODS = 3 * 365


def _times(count: int, origin: dt.datetime | None = None) -> np.ndarray:
    start = origin or dt.datetime(2020, 1, 1, tzinfo=dt.UTC)
    stamp = int(start.timestamp() * 1000)
    return stamp + np.arange(count, dtype=np.int64) * EIGHT_H_MS


def _panel(
    funding: np.ndarray,
    spot: np.ndarray | None = None,
    mark: np.ndarray | None = None,
    rf: np.ndarray | None = None,
) -> CarryPanel:
    count = funding.shape[0]
    assets = funding.shape[1]
    if spot is None:
        spot = np.full((count, assets), 100.0)
    if mark is None:
        mark = np.full((count, assets), 100.0)
    if rf is None:
        rf = np.zeros(count)
    names = ("BTC", "ETH")[:assets]
    return CarryPanel(
        time_ms=_times(count),
        assets=names,
        funding=np.asarray(funding, dtype=float),
        spot=np.asarray(spot, dtype=float),
        mark=np.asarray(mark, dtype=float),
        rf=np.asarray(rf, dtype=float),
    )


def _sim(**overrides: object) -> SimConfig:
    def num(name: str, default: float) -> float:
        value = overrides.get(name, default)
        assert isinstance(value, (int, float))
        return float(value)

    def whole(name: str, default: int) -> int:
        value = overrides.get(name, default)
        assert isinstance(value, int)
        return value

    raw_universe = overrides.get("universe", (0,))
    assert isinstance(raw_universe, tuple)
    universe = tuple(int(column) for column in raw_universe)
    return SimConfig(
        mode=str(overrides.get("mode", "carry")),
        universe=universe,
        hurdle_apr=num("hurdle_apr", 0.0),
        lookback=whole("lookback", 1),
        keep_frac=num("keep_frac", 0.5),
        margin=num("margin", 0.0),
        maintenance=num("maintenance", 0.0),
        drift_band=num("drift_band", 1.0),
        spot_cost=num("spot_cost", 0.0),
        perp_cost=num("perp_cost", 0.0),
        periods_per_year=num("periods_per_year", float(PERIODS)),
    )


def test_trailing_apr_stops_at_the_current_settlement() -> None:
    funding = np.zeros((6, 1))
    funding[3, 0] = 0.01
    funding[4, 0] = 0.5
    base = trailing_apr(funding, 3, 2, float(PERIODS))
    changed = funding.copy()
    changed[4, 0] = -0.4
    assert trailing_apr(changed, 3, 2, float(PERIODS)) == pytest.approx(base)
    leaked = funding.copy()
    leaked[2, 0] = 0.02
    assert trailing_apr(leaked, 3, 2, float(PERIODS)) != pytest.approx(base)


def test_observed_rate_is_not_the_rate_the_new_position_collects() -> None:
    funding = np.zeros((5, 1))
    funding[2, 0] = 0.2
    path = simulate(_panel(funding), 0, 4, _sim(hurdle_apr=0.05, margin=0.0))
    assert path.funding_pnl == pytest.approx(0.0)
    assert path.equity[-1] == pytest.approx(1.0)
    assert path.in_market[2]


def test_position_collects_the_next_settlement() -> None:
    funding = np.full((4, 1), 0.001)
    path = simulate(_panel(funding), 0, 3, _sim(margin=0.0))
    assert path.funding_pnl[0] == pytest.approx(0.001)
    assert path.equity[1] == pytest.approx(1.001)


def test_later_funding_does_not_change_earlier_equity() -> None:
    funding = np.full((8, 1), 0.0002)
    original = simulate(_panel(funding), 1, 4, _sim())
    changed = funding.copy()
    changed[5:, 0] = 0.05
    mutated = simulate(_panel(changed), 1, 4, _sim())
    assert original.equity == pytest.approx(mutated.equity)
    assert original.funding_pnl == pytest.approx(mutated.funding_pnl)


def test_round_trip_fees_match_the_closed_form() -> None:
    funding = np.zeros((3, 1))
    funding[0, 0] = 0.001
    spot_cost = 0.0011
    perp_cost = 0.0006
    margin = 0.10
    path = simulate(
        _panel(funding),
        0,
        1,
        _sim(
            hurdle_apr=0.05,
            margin=margin,
            maintenance=0.01,
            spot_cost=spot_cost,
            perp_cost=perp_cost,
        ),
    )
    notional = 1.0 / (1.0 + margin)
    expected = 1.0 - 2.0 * notional * (spot_cost + perp_cost)
    assert bool(path.in_market[-1]) is False
    assert path.equity[-1] == pytest.approx(expected)
    assert path.fees == pytest.approx(2.0 * notional * (spot_cost + perp_cost))


def test_parallel_move_has_no_price_pnl_and_basis_does() -> None:
    funding = np.full((3, 1), 0.001)
    spot = np.array([[100.0], [110.0], [110.0]])
    mark = np.array([[100.0], [110.0], [110.0]])
    parallel = simulate(_panel(funding, spot, mark), 0, 1, _sim(margin=0.0, maintenance=0.0))
    assert parallel.equity[1] == pytest.approx(1.0011)
    spot_flat = np.full((3, 1), 100.0)
    mark_wide = np.array([[100.0], [120.0], [120.0]])
    basis = simulate(_panel(funding, spot_flat, mark_wide), 0, 1, _sim(margin=0.0, maintenance=0.0))
    assert basis.equity[1] == pytest.approx(1.0 - 0.2 + 0.0012)


def test_drift_rebalance_pays_the_leg_fees() -> None:
    funding = np.full((3, 1), 0.001)
    spot = np.array([[100.0], [100.0], [100.0]])
    mark = np.array([[100.0], [130.0], [130.0]])
    tight = simulate(
        _panel(funding, spot, mark),
        0,
        1,
        _sim(margin=0.0, drift_band=0.05, spot_cost=0.001, perp_cost=0.001, maintenance=-1.0),
    )
    wide = simulate(
        _panel(funding, spot, mark),
        0,
        1,
        _sim(margin=0.0, drift_band=10.0, spot_cost=0.001, perp_cost=0.001, maintenance=-1.0),
    )
    assert tight.traded_notional[1] > 0.0
    assert wide.traded_notional[1] == pytest.approx(0.0)
    assert tight.equity[1] < wide.equity[1]


def test_flat_carry_matches_cash_at_the_tbill() -> None:
    funding = np.zeros((6, 1))
    rf = np.full(6, 0.0001)
    rf[0] = 0.0
    panel = _panel(funding, rf=rf)
    carry = simulate(panel, 0, 5, _sim(hurdle_apr=1.0))
    cash = simulate(panel, 0, 5, _sim(mode="cash"))
    assert carry.equity == pytest.approx(cash.equity)
    assert cash.equity[-1] == pytest.approx((1.0001) ** 5)


def test_margin_call_flattens_when_a_resize_cannot_repair_it() -> None:
    funding = np.full((3, 1), 0.001)
    path = simulate(
        _panel(funding),
        0,
        2,
        _sim(margin=0.10, maintenance=0.50, spot_cost=0.0, perp_cost=0.0),
    )
    assert path.forced_flats >= 1
    assert bool(path.in_market[-1]) is False


def test_a_parallel_rally_resizes_without_a_liquidation() -> None:
    funding = np.full((3, 1), 0.001)
    spot = np.array([[100.0], [110.0], [110.0]])
    mark = np.array([[100.0], [110.0], [110.0]])
    path = simulate(
        _panel(funding, spot, mark),
        0,
        1,
        _sim(margin=0.10, maintenance=0.05, drift_band=0.50),
    )
    assert path.forced_flats == 0
    assert path.in_market[-1]
    assert path.traded_notional[1] > 0.0
    assert path.equity[1] == pytest.approx(1.001)


def test_equity_curve_matches_the_shared_helper() -> None:
    funding = np.full((10, 1), 0.0004)
    spot = np.linspace(100.0, 108.0, 10).reshape(-1, 1)
    mark = spot * 1.002
    path = simulate(
        _panel(funding, spot, mark),
        2,
        9,
        _sim(margin=0.10, maintenance=0.04, drift_band=0.02, spot_cost=0.0002, perp_cost=0.0001),
    )
    assert path.equity == pytest.approx(equity_from_returns(path.period_return))


def test_parameter_selection_ignores_the_test_window() -> None:
    count = 360
    funding = np.zeros((count, 2))
    funding[:180, 0] = 0.0004
    funding[:180, 1] = -0.0005
    funding[180:, 0] = -0.02
    funding[180:, 1] = 0.004
    panel = _panel(funding)
    config = _config(panel)
    original = run_study(panel, config, {"source": "synthetic"})
    corrupted = CarryPanel(
        time_ms=panel.time_ms,
        assets=panel.assets,
        funding=panel.funding.copy(),
        spot=panel.spot.copy(),
        mark=panel.mark.copy(),
        rf=panel.rf.copy(),
    )
    cut = 180
    corrupted.funding[cut:, 0] = -0.2
    corrupted.funding[cut:, 1] = 0.05
    corrupted.spot[cut:] *= 3.0
    corrupted.mark[cut:] *= 0.4
    mutated = run_study(corrupted, config, {"source": "synthetic"})

    def signature(result: dict[str, object]) -> list[tuple[object, ...]]:
        grid = result["grid"]
        assert isinstance(grid, list)
        return [
            (row["assets"], row["hurdle_apr"], round(float(row["validation_excess_sharpe"]), 8))
            for row in grid
        ]

    assert signature(original) == signature(mutated)
    assert original["selected_params"] == mutated["selected_params"]
    selected = original["selected_params"]
    assert isinstance(selected, dict)
    assert selected["assets"] == ["BTC"]


def test_negative_spell_is_the_worst_sum_not_the_longest() -> None:
    times = _times(6)
    rates = np.array([0.01, -0.001, -0.001, 0.01, -0.05, 0.0])
    spell = negative_spells(times, rates)
    assert spell["count"] == pytest.approx(1.0)
    assert spell["sum_of_rates"] == pytest.approx(-0.05)


def test_numerical_dust_is_not_a_sharpe() -> None:
    excess = np.full(40, -1.0e-16)
    excess[0] = -1.2e-16
    assert excess_sharpe(excess, 365.0) == 0.0


def test_sharpe_uses_sample_std_and_365() -> None:
    excess = np.array([0.01, -0.02, 0.015, 0.005, -0.01, 0.02])
    expected = float(excess.mean() / excess.std(ddof=1) * np.sqrt(365.0))
    assert excess_sharpe(excess, 365.0) == pytest.approx(expected)


def test_cached_panel_is_an_eight_hour_grid() -> None:
    path = Path("config/carry.toml")
    if not path.exists():
        pytest.skip("config missing")
    from src.carry.config import load_config

    config = load_config(path)
    if not config.panel_path.exists():
        pytest.skip("panel cache not built")
    panel = load_panel(config)
    deltas = np.diff(panel.time_ms.astype(np.int64))
    assert np.all(deltas == EIGHT_H_MS)
    assert panel.stamp(0) <= dt.datetime(2020, 1, 8, tzinfo=dt.UTC)
    assert panel.stamp(panel.length - 1) >= dt.datetime(2026, 11, 1, tzinfo=dt.UTC)
    assert panel.assets == ("BTC", "ETH")


def _config(panel: CarryPanel) -> CarryConfig:
    del panel
    return CarryConfig(
        assets=("BTC", "ETH"),
        spot_asset="BTC",
        val_start=dt.date(2020, 1, 1),
        test_start=dt.date(2020, 3, 1),
        lookback=4,
        keep_frac=0.5,
        hurdles=(0.0, 0.5),
        universes=(("BTC",), ("ETH",), ("BTC", "ETH")),
        margin_fraction=0.10,
        maintenance_fraction=0.05,
        drift_band=0.05,
        spot_fee_bps=10.0,
        spot_slippage_bps=1.0,
        perp_fee_bps=5.0,
        perp_slippage_bps=1.0,
        periods_per_day=3,
        year_days=365,
        bootstrap_block=5,
        bootstrap_draws=20,
        bootstrap_seed=0,
        full_margin_fraction=1.0,
        full_maintenance_fraction=0.5,
        carry_dir=Path("data/carry"),
        price_dir=Path("data/prices"),
        yield_symbol="^IRX",
        figure_dir=Path("docs/figures"),
        results_path=Path("docs/carry_results.json"),
    )
