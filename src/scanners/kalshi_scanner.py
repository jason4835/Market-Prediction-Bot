from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import httpx

from src.config import get_settings
from src.scanners.base import NormalizedMarket
from src.utils.logging import get_logger
from src.utils.time import get_local_tz, local_now

log = get_logger(__name__)

# Kalshi public market endpoint. Read-only access (no auth required for
# /markets); only trading endpoints need authentication, which we never use.
KALSHI_MARKETS_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"


def _parse_iso(v: Any) -> datetime | None:
    """Parse Kalshi ISO timestamps (UTC) and convert to naive local."""
    if not v:
        return None
    try:
        from zoneinfo import ZoneInfo

        dt = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo("UTC"))
        return dt.astimezone(get_local_tz()).replace(tzinfo=None)
    except (TypeError, ValueError):
        return None


def _cents_to_prob(v: Any) -> float | None:
    """Kalshi reports prices in integer cents (0-100). Convert to 0.0-1.0
    probability. Falls back to treating already-fractional values as-is."""
    try:
        if v is None or v == "":
            return None
        f = float(v)
        if f > 1.0:
            return f / 100.0
        return f
    except (TypeError, ValueError):
        return None


class KalshiScanner:
    source = "kalshi"

    def __init__(self) -> None:
        s = get_settings()
        # Auth not used for /markets — trading auth would only matter if we
        # were placing real orders (which this codebase never does).
        self.api_key = s.KALSHI_API_KEY

    async def fetch_markets(self) -> list[NormalizedMarket]:
        out: list[NormalizedMarket] = []
        cursor: str | None = None
        # Kalshi paginates; pull a few pages then stop so we cap latency.
        for _ in range(3):
            params: dict[str, Any] = {
                "status": "open",
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor
            try:
                async with httpx.AsyncClient(timeout=20.0) as client:
                    resp = await client.get(KALSHI_MARKETS_URL, params=params)
                    resp.raise_for_status()
                    payload = resp.json()
            except Exception as exc:
                log.warning("Kalshi fetch failed (%s); using mock markets", exc)
                return out or self._mock_markets()

            rows = payload.get("markets") or []
            for row in rows:
                try:
                    normalized = self._normalize(row)
                    if normalized is not None:
                        out.append(normalized)
                except Exception as exc:
                    log.debug("Kalshi: skipped malformed row: %s", exc)

            cursor = payload.get("cursor")
            if not cursor:
                break

        if not out:
            log.warning("Kalshi returned 0 markets; falling back to mock")
            return self._mock_markets()
        log.info("Kalshi: %d markets fetched", len(out))
        return out

    def _normalize(self, row: dict) -> NormalizedMarket | None:
        # Use the bid/ask midpoint as our reference price. If only one side is
        # quoted, fall back to that. Many Kalshi markets sit at one-sided
        # quotes and our spread filter will catch the bad ones.
        yes_bid = _cents_to_prob(row.get("yes_bid"))
        yes_ask = _cents_to_prob(row.get("yes_ask"))
        no_bid = _cents_to_prob(row.get("no_bid"))
        no_ask = _cents_to_prob(row.get("no_ask"))

        if yes_bid is not None and yes_ask is not None:
            yes_price = (yes_bid + yes_ask) / 2
        elif yes_ask is not None:
            yes_price = yes_ask
        elif yes_bid is not None:
            yes_price = yes_bid
        elif no_bid is not None and no_ask is not None:
            yes_price = 1.0 - (no_bid + no_ask) / 2
        else:
            return None

        if no_bid is not None and no_ask is not None:
            no_price = (no_bid + no_ask) / 2
        elif no_ask is not None:
            no_price = no_ask
        elif no_bid is not None:
            no_price = no_bid
        else:
            no_price = max(0.0, 1.0 - yes_price)

        # Title fallbacks: Kalshi puts the human-readable question in
        # `title` (and sometimes `subtitle`), while `yes_sub_title` /
        # `no_sub_title` describe each outcome.
        question = (
            row.get("title")
            or (row.get("subtitle") and f"{row.get('series_ticker', '')}: {row['subtitle']}")
            or row.get("ticker")
            or ""
        )
        if not question:
            return None

        external_id = (
            row.get("ticker")
            or row.get("event_ticker")
            or row.get("market_ticker")
            or question[:64]
        )
        if not external_id:
            return None

        # Kalshi reports volume in number of contracts (24h). Treat that as
        # comparable to Polymarket's volume for our opportunity_score; it's
        # not dollar-perfect but it's close enough at the relative-ranking
        # level we're using it for.
        volume = float(row.get("volume_24h") or row.get("volume") or 0.0)
        liquidity = float(row.get("liquidity") or 0.0)
        expires_at = (
            _parse_iso(row.get("close_time"))
            or _parse_iso(row.get("expiration_time"))
            or _parse_iso(row.get("expected_expiration_time"))
        )

        return NormalizedMarket(
            source=self.source,
            external_id=str(external_id),
            question=str(question)[:500],
            yes_price=float(yes_price),
            no_price=float(no_price),
            volume=volume,
            liquidity=liquidity,
            expires_at=expires_at,
        )

    def _mock_markets(self) -> list[NormalizedMarket]:
        """Fallback used only when the real Kalshi API can't be reached."""
        now = local_now()
        return [
            NormalizedMarket(
                source=self.source,
                external_id="kalshi-mock-fed-rate-cut",
                question="Will the Fed cut rates at the next FOMC meeting?",
                yes_price=0.42,
                no_price=0.59,
                volume=12500.0,
                liquidity=4200.0,
                expires_at=now + timedelta(days=21),
            ),
        ]
