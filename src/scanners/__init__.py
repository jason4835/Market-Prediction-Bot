from __future__ import annotations

import asyncio
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import get_settings
from src.models import Market
from src.research.category import classify_market
from src.scanners.base import (
    NormalizedMarket,
    compute_spread,
    opportunity_score,
    passes_filters,
)
from src.scanners.kalshi_scanner import KalshiScanner
from src.scanners.polymarket_scanner import PolymarketScanner
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)


def _upsert_market(db: Session, m: NormalizedMarket) -> Market:
    row = db.scalar(
        select(Market).where(
            Market.source == m.source, Market.external_id == m.external_id
        )
    )
    spread = compute_spread(m)
    score = opportunity_score(m)
    category = classify_market(m.question)
    if row is None:
        row = Market(
            source=m.source,
            external_id=m.external_id,
            question=m.question,
            yes_price=m.yes_price,
            no_price=m.no_price,
            volume=m.volume,
            liquidity=m.liquidity,
            expires_at=m.expires_at,
            spread=spread,
            opportunity_score=score,
            category=category,
            fetched_at=local_now(),
        )
        db.add(row)
    else:
        row.question = m.question
        row.yes_price = m.yes_price
        row.no_price = m.no_price
        row.volume = m.volume
        row.liquidity = m.liquidity
        row.expires_at = m.expires_at
        row.spread = spread
        row.opportunity_score = score
        row.category = category
        row.fetched_at = local_now()
    return row


async def _fetch_all() -> list[NormalizedMarket]:
    scanners = [KalshiScanner(), PolymarketScanner()]
    results: list[NormalizedMarket] = []
    for scanner in scanners:
        try:
            results.extend(await scanner.fetch_markets())
        except Exception as exc:
            log.exception("Scanner %s failed: %s", scanner.source, exc)
    return results


def _get_bot_price_band(db: Session) -> tuple[float, float]:
    """Read min_yes_price / max_yes_price from BotSettings with fallback."""
    from src.models import BotSettings

    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        return 0.05, 0.95
    return float(row.min_yes_price), float(row.max_yes_price)


def scan_all(db: Session) -> list[Market]:
    """Run all scanners, filter, upsert into DB, return ranked Market rows."""
    settings = get_settings()
    raw = asyncio.run(_fetch_all())

    price_min, price_max = _get_bot_price_band(db)

    def keep(m):
        if not passes_filters(
            m,
            min_volume=settings.MIN_VOLUME,
            min_liquidity=settings.MIN_LIQUIDITY,
            max_days_to_expiration=settings.MAX_DAYS_TO_EXPIRATION,
            max_spread=settings.MAX_SPREAD,
        ):
            return False
        # Skip dead / extreme-price markets — these are most often events
        # that have already happened but haven't been formally resolved by
        # the platform yet. Claude would see the result in the news, predict
        # 95%, the bot would compute a fake 0.95 edge and pile in at 0.001.
        yp = float(m.yes_price)
        if yp < price_min or yp > price_max:
            return False
        return True

    filtered = [m for m in raw if keep(m)]
    rows = [_upsert_market(db, m) for m in filtered]
    db.commit()
    rows.sort(key=lambda r: r.opportunity_score, reverse=True)
    log.info(
        "scan_all: %d raw, %d passed filters (price band %.2f-%.2f)",
        len(raw), len(rows), price_min, price_max,
    )
    return rows
