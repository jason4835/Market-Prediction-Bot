from __future__ import annotations

from datetime import datetime, timedelta

import httpx

from src.config import get_settings
from src.scanners.base import NormalizedMarket
from src.utils.logging import get_logger

log = get_logger(__name__)


class PolymarketScanner:
    source = "polymarket"

    def __init__(self) -> None:
        s = get_settings()
        self.api_key = s.POLYMARKET_API_KEY

    async def fetch_markets(self) -> list[NormalizedMarket]:
        if not self.api_key:
            log.info("Polymarket: no API key, using mock markets")
            return self._mock_markets()

        # TODO: implement real Polymarket Gamma/CLOB API call. Reference:
        # https://docs.polymarket.com/
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                # resp = await client.get("https://gamma-api.polymarket.com/markets", params={"active": "true"})
                # resp.raise_for_status()
                # return [self._normalize(m) for m in resp.json()]
                _ = client
                log.warning("Polymarket: live fetch not yet implemented; returning mock markets")
                return self._mock_markets()
        except Exception as exc:
            log.exception("Polymarket fetch failed: %s", exc)
            return self._mock_markets()

    def _mock_markets(self) -> list[NormalizedMarket]:
        now = datetime.utcnow()
        return [
            NormalizedMarket(
                source=self.source,
                external_id="poly-btc-100k-eoy",
                question="Will Bitcoin close above $100,000 by year end?",
                yes_price=0.62,
                no_price=0.40,
                volume=45000.0,
                liquidity=12000.0,
                expires_at=now + timedelta(days=60),
            ),
            NormalizedMarket(
                source=self.source,
                external_id="poly-election-turnout",
                question="Will voter turnout exceed 65% in the next national election?",
                yes_price=0.48,
                no_price=0.53,
                volume=18000.0,
                liquidity=5400.0,
                expires_at=now + timedelta(days=45),
            ),
            NormalizedMarket(
                source=self.source,
                external_id="poly-openai-ipo-2026",
                question="Will OpenAI file for IPO before end of 2026?",
                yes_price=0.18,
                no_price=0.83,
                volume=9200.0,
                liquidity=3100.0,
                expires_at=now + timedelta(days=85),
            ),
        ]
