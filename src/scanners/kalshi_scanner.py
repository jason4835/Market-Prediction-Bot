from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import httpx

from src.config import get_settings
from src.scanners.base import NormalizedMarket
from src.utils.logging import get_logger
from src.utils.time import get_local_tz, local_now

log = get_logger(__name__)

# Kalshi public market endpoint. Read-only; no auth needed for /markets.
KALSHI_MARKETS_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"


def _parse_iso(v: Any) -> datetime | None:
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


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


class KalshiScanner:
    source = "kalshi"

    def __init__(self) -> None:
        s = get_settings()
        self.series = s.kalshi_series_list

    async def fetch_markets(self) -> list[NormalizedMarket]:
        """Query each configured Kalshi SERIES (not the generic open feed, which
        is flooded with auto-generated parlay markets). Aggregate + dedupe."""
        out: dict[str, NormalizedMarket] = {}
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                for series in self.series:
                    try:
                        resp = await client.get(
                            KALSHI_MARKETS_URL,
                            params={"series_ticker": series, "status": "open", "limit": 200},
                        )
                        resp.raise_for_status()
                        rows = resp.json().get("markets", [])
                    except Exception as exc:
                        log.debug("Kalshi series %s fetch failed: %s", series, exc)
                        continue
                    for row in rows:
                        try:
                            m = self._normalize(row)
                            if m is not None:
                                out[m.external_id] = m
                        except Exception as exc:
                            log.debug("Kalshi: skipped malformed row: %s", exc)
        except Exception as exc:
            log.warning("Kalshi fetch failed (%s); using mock markets", exc)
            return self._mock_markets()

        if not out:
            log.warning("Kalshi returned 0 markets from %d series; using mock", len(self.series))
            return self._mock_markets()
        log.info("Kalshi: %d markets fetched from %d series", len(out), len(self.series))
        return list(out.values())

    def _normalize(self, row: dict) -> NormalizedMarket | None:
        # Kalshi prices are dollar strings in *_dollars fields (already 0-1).
        yes_bid = _f(row.get("yes_bid_dollars"))
        yes_ask = _f(row.get("yes_ask_dollars"))
        no_bid = _f(row.get("no_bid_dollars"))
        no_ask = _f(row.get("no_ask_dollars"))

        if yes_bid and yes_ask:
            yes_price = (yes_bid + yes_ask) / 2
        elif yes_ask:
            yes_price = yes_ask
        elif yes_bid:
            yes_price = yes_bid
        elif no_bid and no_ask:
            yes_price = 1.0 - (no_bid + no_ask) / 2
        else:
            return None

        if no_bid and no_ask:
            no_price = (no_bid + no_ask) / 2
        elif no_ask:
            no_price = no_ask
        elif no_bid:
            no_price = no_bid
        else:
            no_price = max(0.0, 1.0 - yes_price)

        # Build a specific question: the title is often generic ("Bitcoin price
        # on Jun 2?"), so append the YES outcome subtitle (the strike/bucket).
        title = (row.get("title") or "").replace("**", "").strip()
        sub = (row.get("yes_sub_title") or "").strip()
        if sub and sub.lower() not in title.lower():
            question = f"{title} — {sub}" if title else sub
        else:
            question = title or row.get("ticker") or ""
        if not question:
            return None

        external_id = row.get("ticker") or row.get("event_ticker") or question[:64]
        if not external_id:
            return None

        # Volume is in volume_fp / volume_24h_fp (contracts). Liquidity is not
        # populated by this endpoint, so use 24h volume as a liquidity proxy
        # (an activity measure that keeps the MIN_LIQUIDITY filter meaningful).
        volume = _f(row.get("volume_24h_fp")) or _f(row.get("volume_fp"))
        liquidity = _f(row.get("liquidity_dollars")) or volume
        expires_at = (
            _parse_iso(row.get("close_time"))
            or _parse_iso(row.get("expected_expiration_time"))
            or _parse_iso(row.get("expiration_time"))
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
