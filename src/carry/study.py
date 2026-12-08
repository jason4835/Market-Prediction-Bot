from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np

from src.carry.config import CarryConfig
from src.carry.metrics import (
    block_bootstrap_sharpe,
    block_bootstrap_sharpe_diff,
    daily_compound,
    drawdown_episode,
    negative_spells,
    performance,
)
from src.carry.panel import CarryPanel, index_on_or_after
from src.carry.simulate import PathResult, SimConfig, simulate


def run_study(
    panel: CarryPanel, config: CarryConfig, manifest: dict[str, object]
) -> dict[str, Any]:
    val_start, val_end, test_start, test_end = _windows(panel, config)
    grid = _score_grid(panel, config, val_start, val_end, test_start, test_end)
    selected = sorted(grid, key=_rank_key)[0]
    assets = tuple(str(name) for name in selected["assets"])
    hurdle = float(selected["hurdle_apr"])
    carry = _run(
        panel,
        config,
        test_start,
        test_end,
        assets,
        hurdle,
        "carry",
        config.margin_fraction,
        config.maintenance_fraction,
        config.spot_cost,
        config.perp_cost,
    )
    plain = _run(
        panel,
        config,
        test_start,
        test_end,
        assets,
        hurdle,
        "carry",
        config.margin_fraction,
        config.maintenance_fraction,
        0.0,
        0.0,
    )
    funded = _run(
        panel,
        config,
        test_start,
        test_end,
        assets,
        hurdle,
        "carry",
        config.full_margin_fraction,
        config.full_maintenance_fraction,
        config.spot_cost,
        config.perp_cost,
    )
    cash = _run(
        panel,
        config,
        test_start,
        test_end,
        assets,
        hurdle,
        "cash",
        config.margin_fraction,
        config.maintenance_fraction,
        config.spot_cost,
        config.perp_cost,
    )
    spot_columns = (panel.column(config.spot_asset),)
    bitcoin = _run_columns(
        panel,
        config,
        test_start,
        test_end,
        spot_columns,
        hurdle,
        "spot",
        config.margin_fraction,
        config.maintenance_fraction,
        config.spot_cost,
        config.perp_cost,
    )
    books: dict[str, Any] = {
        "carry": _with_interval(carry, config),
        "carry_no_cost": _with_interval(plain, config),
        "carry_full_margin": _with_interval(funded, config),
        "cash": _with_interval(cash, config),
        "buy_hold_btc": _with_interval(bitcoin, config),
    }
    excess = {
        name: _excess(path, config.year_days)
        for name, path in {
            "carry": carry,
            "carry_no_cost": plain,
            "carry_full_margin": funded,
            "cash": cash,
            "buy_hold_btc": bitcoin,
        }.items()
    }
    for name, sample in excess.items():
        books[name]["sharpe_ci"] = block_bootstrap_sharpe(
            sample,
            config.bootstrap_block,
            config.bootstrap_draws,
            config.bootstrap_seed,
            float(config.year_days),
        )
    diffs = {
        "carry_minus_cash": block_bootstrap_sharpe_diff(
            excess["carry"],
            excess["cash"],
            config.bootstrap_block,
            config.bootstrap_draws,
            config.bootstrap_seed,
            float(config.year_days),
        ),
        "carry_minus_btc": block_bootstrap_sharpe_diff(
            excess["carry"],
            excess["buy_hold_btc"],
            config.bootstrap_block,
            config.bootstrap_draws,
            config.bootstrap_seed + 1,
            float(config.year_days),
        ),
    }
    curves = {
        "carry": _curve(carry),
        "cash": _curve(cash),
        "buy_hold_btc": _curve(bitcoin),
        "carry_no_cost": _curve(plain),
        "carry_full_margin": _curve(funded),
    }
    return {
        "protocol": _protocol(config),
        "data": _data(panel, config, manifest, val_start, val_end, test_start, test_end),
        "selected_params": {"hurdle_apr": hurdle, "assets": list(assets)},
        "selected_validation": selected["validation"],
        "grid": [
            {
                "hurdle_apr": row["hurdle_apr"],
                "assets": list(row["assets"]),
                "validation_excess_sharpe": row["validation"]["excess_sharpe"],
                "validation_cagr": row["validation"]["cagr"],
                "validation_max_drawdown": row["validation"]["max_drawdown"],
                "test_excess_sharpe": row["test"]["excess_sharpe"],
                "test_cagr": row["test"]["cagr"],
                "test_max_drawdown": row["test"]["max_drawdown"],
            }
            for row in sorted(grid, key=_rank_key)
        ],
        "test": books,
        "sharpe_difference": diffs,
        "spells": {
            "validation": _spells(panel, val_start, val_end),
            "test": _spells(panel, test_start, test_end),
            "full": _spells(panel, config.lookback - 1, panel.length - 1),
        },
        "tails": _tails(panel, carry, bitcoin, test_start, test_end),
        "funding_apr": _funding_apr(panel, test_start, test_end, config.periods_per_year),
        "drawdown": {
            "carry": drawdown_episode(carry.equity, carry.time_ms),
            "buy_hold_btc": drawdown_episode(bitcoin.equity, bitcoin.time_ms),
        },
        "curves": curves,
        "cost_drag_cagr": float(books["carry_no_cost"]["cagr"]) - float(books["carry"]["cagr"]),
    }


def _windows(panel: CarryPanel, config: CarryConfig) -> tuple[int, int, int, int]:
    val_index = index_on_or_after(panel, config.val_start)
    test_index = index_on_or_after(panel, config.test_start)
    val_start = max(val_index, config.lookback - 1)
    val_end = test_index - 1
    test_start = max(test_index, config.lookback - 1)
    test_end = panel.length - 1
    if val_end <= val_start or test_end <= test_start:
        raise RuntimeError("panel does not cover the validation and test windows")
    return (val_start, val_end, test_start, test_end)


def _rank_key(row: dict[str, Any]) -> tuple[float, float, int, float, str]:
    validation = row["validation"]
    assert isinstance(validation, dict)
    assets = row["assets"]
    assert isinstance(assets, tuple)
    return (
        -float(validation["excess_sharpe"]),
        -float(validation["max_drawdown"]),
        len(assets),
        -float(row["hurdle_apr"]),
        ",".join(str(name) for name in assets),
    )


def _sim_config(
    config: CarryConfig,
    columns: tuple[int, ...],
    hurdle: float,
    mode: str,
    margin: float,
    maintenance: float,
    spot_cost: float,
    perp_cost: float,
) -> SimConfig:
    return SimConfig(
        mode=mode,
        universe=columns,
        hurdle_apr=hurdle,
        lookback=config.lookback,
        keep_frac=config.keep_frac,
        margin=margin,
        maintenance=maintenance,
        drift_band=config.drift_band,
        spot_cost=spot_cost,
        perp_cost=perp_cost,
        periods_per_year=config.periods_per_year,
    )


def _run(
    panel: CarryPanel,
    config: CarryConfig,
    start: int,
    end: int,
    assets: tuple[str, ...],
    hurdle: float,
    mode: str,
    margin: float,
    maintenance: float,
    spot_cost: float,
    perp_cost: float,
) -> PathResult:
    columns = tuple(panel.column(asset) for asset in assets)
    return _run_columns(
        panel, config, start, end, columns, hurdle, mode, margin, maintenance, spot_cost, perp_cost
    )


def _run_columns(
    panel: CarryPanel,
    config: CarryConfig,
    start: int,
    end: int,
    columns: tuple[int, ...],
    hurdle: float,
    mode: str,
    margin: float,
    maintenance: float,
    spot_cost: float,
    perp_cost: float,
) -> PathResult:
    return simulate(
        panel,
        start,
        end,
        _sim_config(config, columns, hurdle, mode, margin, maintenance, spot_cost, perp_cost),
    )


def _score_grid(
    panel: CarryPanel,
    config: CarryConfig,
    val_start: int,
    val_end: int,
    test_start: int,
    test_end: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for hurdle in config.hurdles:
        for universe in config.universes:
            validation = performance(
                *_stats_of(
                    _run(
                        panel,
                        config,
                        val_start,
                        val_end,
                        universe,
                        hurdle,
                        "carry",
                        config.margin_fraction,
                        config.maintenance_fraction,
                        config.spot_cost,
                        config.perp_cost,
                    ),
                    config.year_days,
                )
            )
            tested = performance(
                *_stats_of(
                    _run(
                        panel,
                        config,
                        test_start,
                        test_end,
                        universe,
                        hurdle,
                        "carry",
                        config.margin_fraction,
                        config.maintenance_fraction,
                        config.spot_cost,
                        config.perp_cost,
                    ),
                    config.year_days,
                )
            )
            rows.append(
                {
                    "hurdle_apr": hurdle,
                    "assets": universe,
                    "validation": validation,
                    "test": tested,
                }
            )
    return rows


def _stats_of(
    path: PathResult, year_days: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    int,
    int,
]:
    return (
        path.time_ms,
        path.equity,
        path.period_return,
        path.period_rf,
        path.traded_notional,
        path.in_market,
        path.fees,
        path.funding_pnl,
        path.forced_flats,
        year_days,
    )


def _with_interval(path: PathResult, config: CarryConfig) -> dict[str, float]:
    return performance(*_stats_of(path, config.year_days))


def _excess(path: PathResult, year_days: int) -> np.ndarray:
    del year_days
    daily_return, daily_rf, _days = daily_compound(path.time_ms, path.period_return, path.period_rf)
    return daily_return - daily_rf


def _curve(path: PathResult) -> dict[str, object]:
    stamps = [
        dt.datetime.fromtimestamp(int(stamp) / 1000, tz=dt.UTC).isoformat()
        for stamp in path.time_ms
    ]
    return {"time": stamps, "equity": [float(value) for value in path.equity]}


def _spells(panel: CarryPanel, start: int, end: int) -> dict[str, object]:
    out: dict[str, object] = {}
    for asset in panel.assets:
        column = panel.column(asset)
        out[asset] = negative_spells(
            panel.time_ms[start : end + 1], panel.funding[start : end + 1, column]
        )
    return out


def _tails(
    panel: CarryPanel, carry: PathResult, bitcoin: PathResult, start: int, end: int
) -> dict[str, object]:
    carry_return, _carry_rf, carry_days = daily_compound(
        carry.time_ms, carry.period_return, carry.period_rf
    )
    btc_return, _btc_rf, btc_days = daily_compound(
        bitcoin.time_ms, bitcoin.period_return, bitcoin.period_rf
    )
    btc_by_day = {day: float(btc_return[index]) for index, day in enumerate(btc_days)}
    order = list(np.argsort(carry_return)[:5])
    worst_days = []
    for index in order:
        day = carry_days[index]
        worst_days.append(
            {
                "date": day,
                "carry_return": float(carry_return[index]),
                "btc_return": float(btc_by_day.get(day, float("nan"))),
            }
        )
    basis: dict[str, object] = {}
    for asset in panel.assets:
        column = panel.column(asset)
        spot = panel.spot[start : end + 1, column]
        mark = panel.mark[start : end + 1, column]
        gap = mark / spot - 1.0
        worst = int(np.argmax(np.abs(gap)))
        basis[asset] = {
            "max_abs": float(gap[worst]),
            "time": dt.datetime.fromtimestamp(
                int(panel.time_ms[start + worst]) / 1000, tz=dt.UTC
            ).isoformat(),
            "mean": float(np.mean(gap)),
        }
    return {"worst_carry_days": worst_days, "basis": basis, "window_end_index": end}


def _funding_apr(
    panel: CarryPanel, start: int, end: int, periods_per_year: float
) -> dict[str, object]:
    stamps = [
        dt.datetime.fromtimestamp(int(panel.time_ms[index]) / 1000, tz=dt.UTC).isoformat()
        for index in range(start, end + 1)
    ]
    series: dict[str, list[float]] = {}
    for asset in panel.assets:
        column = panel.column(asset)
        rates = panel.funding[start : end + 1, column] * periods_per_year
        series[asset] = [float(value) for value in rates]
    return {"time": stamps, "apr": series}


def _mean_rate(
    panel: CarryPanel, start: int, end: int, periods_per_year: float
) -> dict[str, float]:
    out: dict[str, float] = {}
    for asset in panel.assets:
        column = panel.column(asset)
        rates = panel.funding[start : end + 1, column]
        out[f"{asset}_mean_apr"] = float(np.mean(rates) * periods_per_year)
        out[f"{asset}_frac_negative"] = float(np.mean(rates < 0.0))
    return out


def _data(
    panel: CarryPanel,
    config: CarryConfig,
    manifest: dict[str, object],
    val_start: int,
    val_end: int,
    test_start: int,
    test_end: int,
) -> dict[str, object]:
    return {
        "assets": list(panel.assets),
        "rows": panel.length,
        "start": panel.stamp(0).isoformat(),
        "end": panel.stamp(panel.length - 1).isoformat(),
        "validation_start": panel.stamp(val_start).isoformat(),
        "validation_end": panel.stamp(val_end).isoformat(),
        "test_start": panel.stamp(test_start).isoformat(),
        "test_end": panel.stamp(test_end).isoformat(),
        "manifest": manifest,
        "validation_funding": _mean_rate(panel, val_start, val_end, config.periods_per_year),
        "test_funding": _mean_rate(panel, test_start, test_end, config.periods_per_year),
    }


def _protocol(config: CarryConfig) -> dict[str, object]:
    return {
        "trade": "long spot and short USD-M perpetual, equal dollar notional, sized so spot notional plus initial margin equals allocated equity",
        "signal": "mean of the last lookback settled funding rates, annualized with 3*365, known at that settlement. The position earns the next settlement, not the one just observed",
        "selection_rule": "max validation excess sharpe, then shallower validation drawdown, then fewer assets, then higher entry hurdle",
        "lookback": config.lookback,
        "keep_frac": config.keep_frac,
        "margin_fraction": config.margin_fraction,
        "maintenance_fraction": config.maintenance_fraction,
        "drift_band": config.drift_band,
        "spot_fee_bps": config.spot_fee_bps,
        "spot_slippage_bps": config.spot_slippage_bps,
        "perp_fee_bps": config.perp_fee_bps,
        "perp_slippage_bps": config.perp_slippage_bps,
        "sharpe_definition": "mean(daily return minus compounded lagged T-bill) / sample std of that excess, times sqrt(365). Daily return compounds the 8h bars whose settlement falls on that UTC date",
        "turnover_definition": "half the sum of spot and perpetual notional traded, divided by average equity, per year. Entering both legs of notional N counts as N",
        "cash": "idle USDT earns the lagged 13-week T-bill yield. Posted margin earns zero. Excess return subtracts the T-bill on the whole book",
        "rebalance": "trade when the held set changes, when either leg's dollar notional differs by more than the drift band, or when perp-wallet cash is below maintenance after the mark. A parallel price move that drains the short's wallet is resized, not treated as a price edge",
        "counterparty": "exchange default, auto-deleveraging, insurance-fund socialized losses, and withdrawal halts are not in the PnL",
        "bootstrap": f"circular block bootstrap of daily excess, block {config.bootstrap_block} days, {config.bootstrap_draws} draws, 2.5 and 97.5 percentiles",
    }
