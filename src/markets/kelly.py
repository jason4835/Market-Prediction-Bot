from __future__ import annotations

import math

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
        yes_edge = probability - ask
        no_edge = (1.0 - probability) - (1.0 - bid)
        if yes_edge >= no_edge and yes_edge >= min_edge:
            side = "YES"
        elif no_edge > yes_edge and no_edge >= min_edge:
            side = "NO"
        else:
            curve.append(bankroll)
            continue
        entry = quote_for_side(bid, ask, side)
        if entry is None:
            curve.append(bankroll)
            continue
        fraction = min(max_position_pct, fractional_kelly(probability, entry, kelly_fraction))
        if fraction <= 0 or bankroll <= 0:
            curve.append(bankroll)
            continue
        stake = bankroll * fraction
        contracts = stake / entry
        fee = taker_fee(contracts, entry, multiplier)
        cost = stake + fee
        if cost > bankroll:
            contracts = bankroll / (entry + (fee / contracts if contracts else entry))
            fee = taker_fee(contracts, entry, multiplier)
            cost = contracts * entry + fee
            if cost > bankroll or contracts <= 0:
                curve.append(bankroll)
                continue
        won = (side == "YES" and outcome == 1) or (side == "NO" and outcome == 0)
        payout = contracts if won else 0.0
        bankroll = bankroll - cost + payout
        trades += 1
        wins += int(won)
        peak = max(peak, bankroll)
        if peak > 0:
            worst = min(worst, bankroll / peak - 1.0)
        curve.append(bankroll)
    return {
        "final_bankroll": float(bankroll),
        "total_return": float(bankroll - 1.0),
        "max_drawdown": float(worst),
        "n_trades": trades,
        "n_wins": wins,
        "hit_rate": float(wins / trades) if trades else 0.0,
        "equity": [float(value) for value in curve],
    }
