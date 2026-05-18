from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

import httpx

from src.scanners.base import NormalizedMarket
from src.utils.logging import get_logger
from src.utils.time import get_local_tz, local_now

log = get_logger(__name__)

GAMMA_URL = "https://gamma-api.polymarket.com/markets"


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _parse_iso(v: Any) -> datetime | None:
    """Parse Polymarket ISO timestamps (Gamma sends UTC) and convert to naive local.

    Defensive: if the string is naive (no Z, no offset), assume UTC rather than
    silently treating it as local — Polymarket has never been observed to send
    naive timestamps, but the consequence of guessing wrong is bad.
    """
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


def _parse_outcome_prices(raw: Any) -> tuple[float, float] | None:
    """Polymarket returns outcomePrices as a JSON-encoded string like '["0.62", "0.38"]'."""
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    try:
        return float(raw[0]), float(raw[1])
    except (TypeError, ValueError):
        return None


def fetch_resolution_status(external_id: str) -> tuple[bool, float | None]:
    """Synchronous single-market resolution check against Polymarket Gamma.

    Returns (is_closed, final_yes_price). Bypasses the active=true filter the
    main scanner uses, so it can see markets after they've been closed or
    resolved early (e.g., a team-eliminated NBA Finals winner market that we
    still hold a paper position on).
    """
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(GAMMA_URL, params={"id": external_id})
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        log.warning("Polymarket resolution check failed for %s: %s", external_id, exc)
        return False, None

    rows = data if isinstance(data, list) else data.get("markets", [])
    for row in rows:
        if str(row.get("id")) != str(external_id):
            continue
        is_closed = bool(row.get("closed", False))
        prices = _parse_outcome_prices(row.get("outcomePrices") or row.get("outcome_prices"))
        yes_price = prices[0] if prices else None
        return is_closed, yes_price
    return False, None


class PolymarketScanner:
    source = "polymarket"

    async def fetch_markets(self) -> list[NormalizedMarket]:
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(
                    GAMMA_URL,
                    params={
                        "active": "true",
                        "closed": "false",
                        "archived": "false",
                        "limit": 200,
                        "order": "volumeNum",
                        "ascending": "false",
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            log.warning("Polymarket Gamma fetch failed (%s); using mock markets", exc)
            return self._mock_markets()

        # Gamma may return a list directly or {"markets": [...]}
        rows = payload if isinstance(payload, list) else payload.get("markets", [])

        out: list[NormalizedMarket] = []
        for row in rows:
            try:
                normalized = self._normalize(row)
                if normalized is not None:
                    out.append(normalized)
            except Exception as exc:
                log.debug("Polymarket: skipped malformed row: %s", exc)
        log.info("Polymarket Gamma: %d markets fetched", len(out))
        return out

    def _normalize(self, row: dict) -> NormalizedMarket | None:
        # Only keep binary YES/NO markets
        prices = _parse_outcome_prices(row.get("outcomePrices") or row.get("outcome_prices"))
        if prices is None:
            return None
        yes_price, no_price = prices

        question = row.get("question") or row.get("title") or row.get("slug") or ""
        external_id = (
            str(row.get("id"))
            or row.get("conditionId")
            or row.get("slug")
            or question[:64]
        )
        if not external_id or not question:
            return None

        volume = _to_float(row.get("volumeNum") or row.get("volume"))
        liquidity = _to_float(row.get("liquidityNum") or row.get("liquidity"))
        expires_at = (
            _parse_iso(row.get("endDate"))
            or _parse_iso(row.get("end_date_iso"))
            or _parse_iso(row.get("end_date"))
        )

        return NormalizedMarket(
            source=self.source,
            external_id=str(external_id),
            question=str(question),
            yes_price=yes_price,
            no_price=no_price,
            volume=volume,
            liquidity=liquidity,
            expires_at=expires_at,
        )

    def _mock_markets(self) -> list[NormalizedMarket]:
        now = local_now()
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
        ]
