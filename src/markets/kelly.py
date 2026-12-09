from __future__ import annotations

import math
from collections.abc import Sequence

from src.risk.kelly import fractional_kelly


def taker_fee(contracts: float, price: float, multiplier: float) -> float:
    if contracts <= 0 or price <= 0 or price >= 1 or multiplier <= 0:
        return 0.0
    raw = multiplier * contracts * price * (1.0 - price)
    return math.ceil(raw * 10000.0 - 1e-9) / 10000.0


def quote_for_side(yes_bid: float, yes_ask: float, side: str) -> float | None:
    if side == "YES":
        price = yes_ask
    else:
        price = 1.0 - yes_bid
    if not math.isfinite(price) or price <= 0.0 or price >= 1.0:
        return None
    return float(price)


def _side_probability(probability: float, side: str) -> float:
    if side == "YES":
        return probability
    return 1.0 - probability


def _fill_to_cash(
    entry: float, multiplier: float, cash: float, wanted: float
) -> tuple[float, float, float] | None:
    if wanted <= 0 or cash <= 0 or entry <= 0:
        return None
    contracts = wanted / entry
    fee = taker_fee(contracts, entry, multiplier)
    cost = wanted + fee
    if cost > cash:
        lo = 0.0
        hi = cash / entry
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            fee_mid = taker_fee(mid, entry, multiplier)
            if mid * entry + fee_mid <= cash:
                lo = mid
            else:
                hi = mid
        contracts = lo
        fee = taker_fee(contracts, entry, multiplier)
        cost = contracts * entry + fee
        if cost > cash + 1e-12 or contracts <= 0:
            return None
    if contracts <= 0:
        return None
    return contracts, fee, cost


def simulate_kelly_book(
    probabilities: list[float],
    outcomes: list[int],
    yes_bids: list[float],
    yes_asks: list[float],
    fee_multipliers: list[float],
    *,
    kelly_fraction: float,
    min_edge: float,
    max_position_pct: float,
    forecast_times: Sequence[object] | None = None,
    resolution_times: Sequence[object] | None = None,
) -> dict[str, object]:
    if (forecast_times is None) != (resolution_times is None):
        raise ValueError("forecast times and resolution times are both required")
    if forecast_times is None or resolution_times is None:
        return _simulate_immediate(
            probabilities,
            outcomes,
            yes_bids,
            yes_asks,
            fee_multipliers,
            kelly_fraction=kelly_fraction,
            min_edge=min_edge,
            max_position_pct=max_position_pct,
        )
    return _simulate_reserved(
        probabilities,
        outcomes,
        yes_bids,
        yes_asks,
        fee_multipliers,
        list(forecast_times),
        list(resolution_times),
        kelly_fraction=kelly_fraction,
        min_edge=min_edge,
        max_position_pct=max_position_pct,
    )


def _choose_side(
    probability: float, bid: float, ask: float, min_edge: float
) -> tuple[str, float] | None:
    yes_edge = probability - ask
    no_edge = (1.0 - probability) - (1.0 - bid)
    if yes_edge >= no_edge and yes_edge >= min_edge:
        return "YES", yes_edge
    if no_edge > yes_edge and no_edge >= min_edge:
        return "NO", no_edge
    return None


def _simulate_immediate(
    probabilities: list[float],
    outcomes: list[int],
    yes_bids: list[float],
    yes_asks: list[float],
    fee_multipliers: list[float],
    *,
    kelly_fraction: float,
    min_edge: float,
    max_position_pct: float,
) -> dict[str, object]:
    bankroll = 1.0
    peak = 1.0
    worst = 0.0
    curve = [1.0]
    trades = 0
    wins = 0
    for probability, outcome, bid, ask, multiplier in zip(
        probabilities, outcomes, yes_bids, yes_asks, fee_multipliers, strict=True
    ):
        spread = ask - bid
        if spread < 0 or not math.isfinite(spread):
            curve.append(bankroll)
            continue
        chosen = _choose_side(probability, bid, ask, min_edge)
        if chosen is None:
            curve.append(bankroll)
            continue
        side, _edge = chosen
        entry = quote_for_side(bid, ask, side)
        if entry is None or bankroll <= 0:
            curve.append(bankroll)
            continue
        fraction = min(
            max_position_pct,
            fractional_kelly(_side_probability(probability, side), entry, kelly_fraction),
        )
        if fraction <= 0:
            curve.append(bankroll)
            continue
        filled = _fill_to_cash(entry, multiplier, bankroll, bankroll * fraction)
        if filled is None:
            curve.append(bankroll)
            continue
        contracts, fee, cost = filled
        won = (side == "YES" and outcome == 1) or (side == "NO" and outcome == 0)
        payout = contracts if won else 0.0
        bankroll = bankroll - cost + payout
        trades += 1
        wins += int(won)
        peak = max(peak, bankroll)
        if peak > 0:
            worst = min(worst, bankroll / peak - 1.0)
        curve.append(bankroll)
    return _summary(bankroll, worst, trades, wins, curve)


def _simulate_reserved(
    probabilities: list[float],
    outcomes: list[int],
    yes_bids: list[float],
    yes_asks: list[float],
    fee_multipliers: list[float],
    forecast_times: list[object],
    resolution_times: list[object],
    *,
    kelly_fraction: float,
    min_edge: float,
    max_position_pct: float,
) -> dict[str, object]:
    if not (
        len(probabilities)
        == len(outcomes)
        == len(yes_bids)
        == len(yes_asks)
        == len(fee_multipliers)
        == len(forecast_times)
        == len(resolution_times)
    ):
        raise ValueError("Kelly inputs must have the same length")
    cash = 1.0
    open_positions: list[tuple[object, float, float]] = []
    peak = 1.0
    worst = 0.0
    curve = [1.0]
    trades = 0
    wins = 0

    def equity() -> float:
        return cash + sum(basis for _when, basis, _payout in open_positions)

    def mark(level: float) -> None:
        nonlocal peak, worst
        peak = max(peak, level)
        if peak > 0:
            worst = min(worst, level / peak - 1.0)

    def settle_through(when: object) -> None:
        nonlocal cash
        still: list[tuple[object, float, float]] = []
        for resolution, basis, payout in open_positions:
            if resolution <= when:
                cash += payout
            else:
                still.append((resolution, basis, payout))
        open_positions[:] = still

    rows = zip(
        probabilities,
        outcomes,
        yes_bids,
        yes_asks,
        fee_multipliers,
        forecast_times,
        resolution_times,
        strict=True,
    )
    for probability, outcome, bid, ask, multiplier, forecast, resolution in rows:
        settle_through(forecast)
        level = equity()
        mark(level)
        spread = ask - bid
        if spread < 0 or not math.isfinite(spread):
            curve.append(level)
            continue
        chosen = _choose_side(probability, bid, ask, min_edge)
        if chosen is None or level <= 0 or cash <= 0:
            curve.append(equity())
            continue
        side, _edge = chosen
        entry = quote_for_side(bid, ask, side)
        if entry is None:
            curve.append(equity())
            continue
        fraction = min(
            max_position_pct,
            fractional_kelly(_side_probability(probability, side), entry, kelly_fraction),
        )
        if fraction <= 0:
            curve.append(equity())
            continue
        filled = _fill_to_cash(entry, multiplier, cash, level * fraction)
        if filled is None:
            curve.append(equity())
            continue
        contracts, _fee, cost = filled
        won = (side == "YES" and outcome == 1) or (side == "NO" and outcome == 0)
        payout = contracts if won else 0.0
        basis = contracts * entry
        cash -= cost
        open_positions.append((resolution, basis, payout))
        trades += 1
        wins += int(won)
        level = equity()
        mark(level)
        curve.append(level)
    if resolution_times:
        settle_through(max(resolution_times))
    final = equity()
    mark(final)
    if not curve or abs(curve[-1] - final) > 1e-12:
        curve.append(final)
    return _summary(final, worst, trades, wins, curve)


def _summary(
    bankroll: float, worst: float, trades: int, wins: int, curve: list[float]
) -> dict[str, object]:
    return {
        "final_bankroll": float(bankroll),
        "total_return": float(bankroll - 1.0),
        "max_drawdown": float(worst),
        "n_trades": trades,
        "n_wins": wins,
        "hit_rate": float(wins / trades) if trades else 0.0,
        "equity": [float(value) for value in curve],
    }
