from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.carry.panel import CarryPanel


@dataclass(frozen=True)
class SimConfig:
    mode: str
    universe: tuple[int, ...]
    hurdle_apr: float
    lookback: int
    keep_frac: float
    margin: float
    maintenance: float
    drift_band: float
    spot_cost: float
    perp_cost: float
    periods_per_year: float


@dataclass(frozen=True)
class PathResult:
    time_ms: np.ndarray
    equity: np.ndarray
    period_return: np.ndarray
    period_rf: np.ndarray
    funding_pnl: np.ndarray
    traded_notional: np.ndarray
    in_market: np.ndarray
    forced_flats: int
    fees: float


def trailing_apr(
    funding: np.ndarray, index: int, lookback: int, periods_per_year: float
) -> np.ndarray:
    window = funding[index - lookback + 1 : index + 1]
    return np.asarray(window.mean(axis=0) * periods_per_year, dtype=float)


def _book_equity(cash: float, spot_qty: np.ndarray, spot_px: np.ndarray) -> float:
    return float(cash + np.dot(spot_qty, spot_px))


def _perp_notional(perp_qty: np.ndarray, mark_px: np.ndarray) -> float:
    return float(np.dot(np.abs(perp_qty), mark_px))


def _idle(cash: float, perp_qty: np.ndarray, mark_px: np.ndarray, margin: float) -> float:
    need = margin * _perp_notional(perp_qty, mark_px)
    return max(0.0, cash - need)


def _apply_trade(
    cash: float,
    spot_qty: np.ndarray,
    perp_qty: np.ndarray,
    target_spot: np.ndarray,
    target_perp: np.ndarray,
    spot_px: np.ndarray,
    mark_px: np.ndarray,
    spot_cost: float,
    perp_cost: float,
) -> tuple[float, float, float]:
    fees = 0.0
    traded = 0.0
    for col in range(spot_qty.shape[0]):
        spot_delta = float(target_spot[col] - spot_qty[col])
        if spot_delta > 0.0:
            gross = spot_delta * float(spot_px[col])
            fee = gross * spot_cost
            cash -= gross + fee
            fees += fee
            traded += gross
        elif spot_delta < 0.0:
            gross = -spot_delta * float(spot_px[col])
            fee = gross * spot_cost
            cash += gross - fee
            fees += fee
            traded += gross
        spot_qty[col] = target_spot[col]
        perp_delta = float(target_perp[col] - perp_qty[col])
        gross_perp = abs(perp_delta) * float(mark_px[col])
        fee_perp = gross_perp * perp_cost
        cash -= fee_perp
        fees += fee_perp
        traded += gross_perp
        perp_qty[col] = target_perp[col]
    return (cash, fees, traded)


def _targets(
    equity: float,
    columns: list[int],
    spot_px: np.ndarray,
    mark_px: np.ndarray,
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    target_spot = np.zeros(spot_px.shape[0], dtype=float)
    target_perp = np.zeros(mark_px.shape[0], dtype=float)
    if equity <= 0.0 or not columns:
        return (target_spot, target_perp)
    share = equity / float(len(columns))
    for col in columns:
        notional = share / (1.0 + margin)
        target_spot[col] = notional / float(spot_px[col])
        target_perp[col] = -notional / float(mark_px[col])
    return (target_spot, target_perp)


def _hedge_gap(
    spot_qty: np.ndarray,
    perp_qty: np.ndarray,
    spot_px: np.ndarray,
    mark_px: np.ndarray,
    columns: list[int],
) -> float:
    worst = 0.0
    for col in columns:
        spot_notional = abs(float(spot_qty[col] * spot_px[col]))
        perp_notional = abs(float(perp_qty[col] * mark_px[col]))
        base = max(spot_notional, perp_notional)
        if base <= 0.0:
            continue
        worst = max(worst, abs(spot_notional - perp_notional) / base)
    return worst


def _choose(
    apr: np.ndarray,
    held: set[int],
    universe: tuple[int, ...],
    hurdle_apr: float,
    keep_frac: float,
) -> list[int]:
    chosen: list[int] = []
    keep_line = hurdle_apr * keep_frac
    for col in universe:
        level = float(apr[col])
        if col in held:
            if level >= keep_line:
                chosen.append(col)
        elif level >= hurdle_apr:
            chosen.append(col)
    return chosen


def _flatten(
    cash: float,
    spot_qty: np.ndarray,
    perp_qty: np.ndarray,
    spot_px: np.ndarray,
    mark_px: np.ndarray,
    spot_cost: float,
    perp_cost: float,
) -> tuple[float, float, float]:
    zeros_spot = np.zeros_like(spot_qty)
    zeros_perp = np.zeros_like(perp_qty)
    return _apply_trade(
        cash,
        spot_qty,
        perp_qty,
        zeros_spot,
        zeros_perp,
        spot_px,
        mark_px,
        spot_cost,
        perp_cost,
    )


def simulate(panel: CarryPanel, start: int, end: int, config: SimConfig) -> PathResult:
    if start < config.lookback - 1:
        raise ValueError("signal lookback reaches before the panel")
    if end <= start:
        raise ValueError("simulation window is empty")
    count = panel.funding.shape[1]
    spot_qty = np.zeros(count, dtype=float)
    perp_qty = np.zeros(count, dtype=float)
    cash = 1.0
    held: set[int] = set()
    forced = 0
    total_fees = 0.0
    times = [int(panel.time_ms[start])]
    equity = [1.0]
    traded = [0.0]
    in_market = [False]
    funding_pnl: list[float] = []
    period_rf: list[float] = []

    def trade_to(index: int, columns: list[int], equity_now: float) -> float:
        nonlocal cash, total_fees
        target_spot, target_perp = _targets(
            equity_now, columns, panel.spot[index], panel.mark[index], config.margin
        )
        cash, fees, gross = _apply_trade(
            cash,
            spot_qty,
            perp_qty,
            target_spot,
            target_perp,
            panel.spot[index],
            panel.mark[index],
            config.spot_cost,
            config.perp_cost,
        )
        total_fees += fees
        return gross

    if config.mode == "carry":
        apr = trailing_apr(panel.funding, start, config.lookback, config.periods_per_year)
        chosen = _choose(apr, held, config.universe, config.hurdle_apr, config.keep_frac)
        if chosen:
            traded[0] = trade_to(start, chosen, _book_equity(cash, spot_qty, panel.spot[start]))
            held = set(chosen)
    elif config.mode == "spot":
        column = config.universe[0]
        price = float(panel.spot[start, column])
        target_spot = np.zeros(count, dtype=float)
        target_perp = np.zeros(count, dtype=float)
        target_spot[column] = cash / (price * (1.0 + config.spot_cost))
        cash, fees, gross = _apply_trade(
            cash,
            spot_qty,
            perp_qty,
            target_spot,
            target_perp,
            panel.spot[start],
            panel.mark[start],
            config.spot_cost,
            config.perp_cost,
        )
        total_fees += fees
        traded[0] = gross
        held = {column}
    elif config.mode != "cash":
        raise ValueError(f"unknown simulation mode {config.mode}")

    in_market[0] = bool(np.any(np.abs(perp_qty) > 0.0) or np.any(spot_qty > 0.0))
    idle = (
        cash if config.mode != "carry" else _idle(cash, perp_qty, panel.mark[start], config.margin)
    )
    if config.mode == "spot":
        idle = max(0.0, cash)

    for index in range(start + 1, end + 1):
        cash += float(np.dot(perp_qty, panel.mark[index] - panel.mark[index - 1]))
        funded = 0.0
        if config.mode == "carry":
            for col in range(count):
                quantity = float(perp_qty[col])
                if quantity != 0.0:
                    funded += (
                        -quantity * float(panel.mark[index, col]) * float(panel.funding[index, col])
                    )
            cash += funded
        cash += idle * float(panel.rf[index])
        step_traded = 0.0
        if config.mode == "carry":
            notional = _perp_notional(perp_qty, panel.mark[index])
            equity_now = _book_equity(cash, spot_qty, panel.spot[index])
            wallet_tight = notional > 0.0 and cash < config.maintenance * notional
            if equity_now <= 0.0:
                if notional > 0.0 or float(np.sum(np.abs(spot_qty))) > 0.0:
                    cash, fees, step_traded = _flatten(
                        cash,
                        spot_qty,
                        perp_qty,
                        panel.spot[index],
                        panel.mark[index],
                        config.spot_cost,
                        config.perp_cost,
                    )
                    total_fees += fees
                    forced += 1
                held = set()
            else:
                apr = trailing_apr(panel.funding, index, config.lookback, config.periods_per_year)
                chosen = _choose(apr, held, config.universe, config.hurdle_apr, config.keep_frac)
                changed = set(chosen) != held
                gap = (
                    _hedge_gap(spot_qty, perp_qty, panel.spot[index], panel.mark[index], chosen)
                    if chosen
                    else 0.0
                )
                if changed or (bool(chosen) and (gap > config.drift_band or wallet_tight)):
                    equity_now = _book_equity(cash, spot_qty, panel.spot[index])
                    step_traded = trade_to(index, chosen, equity_now)
                    held = set(chosen)
                    notional = _perp_notional(perp_qty, panel.mark[index])
                    if notional > 0.0 and cash < config.maintenance * notional:
                        cash, fees, extra = _flatten(
                            cash,
                            spot_qty,
                            perp_qty,
                            panel.spot[index],
                            panel.mark[index],
                            config.spot_cost,
                            config.perp_cost,
                        )
                        total_fees += fees
                        step_traded += extra
                        forced += 1
                        held = set()
        funding_pnl.append(funded)
        period_rf.append(float(panel.rf[index]))
        mark_equity = _book_equity(cash, spot_qty, panel.spot[index])
        equity.append(mark_equity)
        times.append(int(panel.time_ms[index]))
        traded.append(step_traded)
        in_market.append(bool(np.any(np.abs(perp_qty) > 0.0) or np.any(spot_qty > 0.0)))
        if config.mode == "carry":
            idle = _idle(cash, perp_qty, panel.mark[index], config.margin)
        else:
            idle = max(0.0, cash)

    curve = np.asarray(equity, dtype=float)
    previous = curve[:-1]
    current = curve[1:]
    returns = np.zeros(current.shape[0], dtype=float)
    alive = previous != 0.0
    returns[alive] = current[alive] / previous[alive] - 1.0
    return PathResult(
        time_ms=np.asarray(times, dtype=np.int64),
        equity=curve,
        period_return=returns,
        period_rf=np.asarray(period_rf, dtype=float),
        funding_pnl=np.asarray(funding_pnl, dtype=float),
        traded_notional=np.asarray(traded, dtype=float),
        in_market=np.asarray(in_market, dtype=bool),
        forced_flats=forced,
        fees=total_fees,
    )
