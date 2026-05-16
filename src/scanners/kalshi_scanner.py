from __future__ import annotations

from datetime import datetime, timedelta

import httpx

from src.config import get_settings
from src.scanners.base import NormalizedMarket
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)


class KalshiScanner:
    source = "kalshi"

    def __init__(self) -> None:
        s = get_settings()
        self.api_key = s.KALSHI_API_KEY
        self.api_secret = s.KALSHI_API_SECRET

    async def fetch_markets(self) -> list[NormalizedMarket]:
        if not self.api_key:
            log.info("Kalshi: no API key, using mock markets")
            return self._mock_markets()

        # TODO: implement real Kalshi API call. Reference:
        # https://trading-api.readme.io/reference/getmarkets
        # endpoint = "https://trading-api.kalshi.com/trade-api/v2/markets"
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                # TODO: authenticate with self.api_key / self.api_secret
                # resp = await client.get(endpoint, params={"status": "open", "limit": 100})
                # resp.raise_for_status()
                # data = resp.json()
                # return [self._normalize(m) for m in data.get("markets", [])]
                _ = client  # keep imported usage
                log.warning("Kalshi: live fetch not yet implemented; returning mock markets")
                return self._mock_markets()
        except Exception as exc:
            log.exception("Kalshi fetch failed: %s", exc)
            return self._mock_markets()

    def _mock_markets(self) -> list[NormalizedMarket]:
        now = local_now()
        return [
            NormalizedMarket(
                source=self.source,
                external_id="kalshi-fed-rate-cut-2026",
                question="Will the Fed cut rates at the next FOMC meeting?",
                yes_price=0.42,
                no_price=0.59,
                volume=12500.0,
                liquidity=4200.0,
                expires_at=now + timedelta(days=21),
            ),
            NormalizedMarket(
                source=self.source,
                external_id="kalshi-cpi-above-3",
                question="Will the next CPI YoY print be above 3.0%?",
                yes_price=0.31,
                no_price=0.70,
                volume=8600.0,
                liquidity=2900.0,
                expires_at=now + timedelta(days=14),
            ),
            NormalizedMarket(
                source=self.source,
                external_id="kalshi-spx-record-high",
                question="Will the S&P 500 close at a record high this week?",
                yes_price=0.55,
                no_price=0.47,
                volume=20100.0,
                liquidity=6800.0,
                expires_at=now + timedelta(days=4),
            ),
        ]
