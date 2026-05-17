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


def scan_all(db: Session) -> list[Market]:
    """Run all scanners, filter, upsert into DB, return ranked Market rows."""
    settings = get_settings()
    raw = asyncio.run(_fetch_all())

    filtered = [
        m
        for m in raw
        if passes_filters(
            m,
            min_volume=settings.MIN_VOLUME,
            min_liquidity=settings.MIN_LIQUIDITY,
            max_days_to_expiration=settings.MAX_DAYS_TO_EXPIRATION,
            max_spread=settings.MAX_SPREAD,
        )
    ]

    rows = [_upsert_market(db, m) for m in filtered]
    db.commit()
    rows.sort(key=lambda r: r.opportunity_score, reverse=True)
    log.info("scan_all: %d raw, %d passed filters", len(raw), len(rows))
    return rows
