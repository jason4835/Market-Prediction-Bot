from __future__ import annotations

from datetime import datetime
from typing import Optional, Protocol

from pydantic import BaseModel

from src.utils.time import local_now


class NormalizedMarket(BaseModel):
    source: str
    external_id: str
    question: str
    yes_price: float
    no_price: float
    volume: float = 0.0
    liquidity: float = 0.0
    expires_at: Optional[datetime] = None


class MarketScanner(Protocol):
    source: str

    async def fetch_markets(self) -> list[NormalizedMarket]: ...


def compute_spread(m: NormalizedMarket) -> float:
    # Two-sided implied probabilities should sum to ~1.0; deviation is the spread cost.
    return max(0.0, abs((m.yes_price + m.no_price) - 1.0))


def days_to_expiration(m: NormalizedMarket, now: Optional[datetime] = None) -> float:
    if m.expires_at is None:
        return 9999.0
    now = now or local_now()
    return max(0.0, (m.expires_at - now).total_seconds() / 86400.0)


def opportunity_score(m: NormalizedMarket) -> float:
    spread = compute_spread(m)
    dte = days_to_expiration(m)
    return m.volume * max(0.0, 1.0 - spread) / max(dte, 1.0)


def passes_filters(
    m: NormalizedMarket,
    *,
    min_volume: float,
    min_liquidity: float,
    max_days_to_expiration: int,
    max_spread: float,
) -> bool:
    if m.volume < min_volume:
        return False
    if m.liquidity < min_liquidity:
        return False
    if days_to_expiration(m) > max_days_to_expiration:
        return False
    if compute_spread(m) > max_spread:
        return False
    if not (0.0 <= m.yes_price <= 1.0) or not (0.0 <= m.no_price <= 1.0):
        return False
    return True
