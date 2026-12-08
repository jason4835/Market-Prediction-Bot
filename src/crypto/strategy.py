from __future__ import annotations

from dataclasses import dataclass

from src.crypto.data import FundingQuote

DEFAULT_UNIVERSE = [
    "BTC",
    "ETH",
    "SOL",
    "XRP",
    "DOGE",
    "BNB",
    "ADA",
    "AVAX",
    "LINK",
    "LTC",
]


@dataclass
class CarryParams:
    top_n: int = 5
    hurdle_apr: float = 0.06
    keep_frac: float = 0.4
    rebalance_days: int = 7
    per_position_pct: float = 0.25
    fee_bps: float = 3.0


def select_carry(
    quotes: list[FundingQuote], p: CarryParams, held: set[str] | None = None
) -> dict[str, float]:
    held = held or set()
    by_coin = {q.coin: q for q in quotes}
    keep = [
        c for c in held if c in by_coin and by_coin[c].funding_apr >= p.hurdle_apr * p.keep_frac
    ]
    cand = sorted(
        [q for q in quotes if q.funding_apr >= p.hurdle_apr and q.coin not in keep],
        key=lambda q: q.funding_apr,
        reverse=True,
    )
    slots = max(0, p.top_n - len(keep))
    chosen = keep + [q.coin for q in cand[:slots]]
    if not chosen:
        return {}
    w = min(p.per_position_pct, 1.0 / len(chosen))
    return {c: w for c in chosen}
