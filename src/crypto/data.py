"""Crypto perpetual funding-rate data — OKX public API (keyless), with a
Hyperliquid fallback. Both are reachable from US-hosted servers (the geo-block
on Binance is the reason we don't use it).

Funding is the periodic payment between perp longs and shorts that keeps the
perp pegged to spot. When it's positive (the usual state — crypto has
structural long-leverage demand), shorts get paid. A delta-neutral book
(long spot + short perp) harvests that payment with no price exposure.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from src.utils.logging import get_logger

log = get_logger(__name__)

OKX = "https://www.okx.com/api/v5/public"
# OKX settles funding every 8h → 3 payments/day.
PERIODS_PER_YEAR = 3 * 365


@dataclass
class FundingQuote:
    coin: str           # "BTC"
    inst_id: str        # "BTC-USDT-SWAP"
    funding_rate: float # per 8h (e.g. 0.0001 = 0.01%)
    funding_apr: float  # annualized
    next_funding_time: int | None
    mark_price: float | None


def inst_for(coin: str) -> str:
    return f"{coin.upper()}-USDT-SWAP"


def coin_of(inst_id: str) -> str:
    return inst_id.split("-")[0]


def fetch_current_funding(coins: list[str]) -> list[FundingQuote]:
    """Live funding rate for each coin. Skips any that error."""
    out: list[FundingQuote] = []
    with httpx.Client(timeout=15.0) as client:
        for coin in coins:
            inst = inst_for(coin)
            try:
                resp = client.get(f"{OKX}/funding-rate", params={"instId": inst})
                resp.raise_for_status()
                d = resp.json().get("data", [])
                if not d:
                    continue
                rate = float(d[0].get("fundingRate") or 0.0)
                nxt = d[0].get("nextFundingTime")
                mark = _mark_price(client, inst)
                out.append(FundingQuote(coin.upper(), inst, rate, rate * PERIODS_PER_YEAR,
                                        int(nxt) if nxt else None, mark))
            except Exception as exc:
                log.debug("OKX funding fetch failed for %s: %s", inst, exc)
    return out


def _mark_price(client: httpx.Client, inst: str) -> float | None:
    try:
        resp = client.get(f"{OKX}/mark-price", params={"instType": "SWAP", "instId": inst})
        resp.raise_for_status()
        d = resp.json().get("data", [])
        return float(d[0]["markPx"]) if d else None
    except Exception:
        return None


def fetch_funding_history(coin: str, max_points: int = 300) -> list[tuple[int, float]]:
    """Return [(funding_time_ms, realized_rate), ...] oldest-first, up to
    `max_points`. OKX keeps ~3 months on the public endpoint."""
    inst = inst_for(coin)
    rows: list[tuple[int, float]] = []
    seen: set[int] = set()
    after: int | None = None
    with httpx.Client(timeout=15.0) as client:
        for _ in range(max_points // 100 + 1):
            params = {"instId": inst, "limit": 100}
            if after:
                params["after"] = after
            try:
                resp = client.get(f"{OKX}/funding-rate-history", params=params)
                resp.raise_for_status()
                d = resp.json().get("data", [])
            except Exception as exc:
                log.debug("OKX funding history failed for %s: %s", inst, exc)
                break
            if not d:
                break
            fresh = [x for x in d if int(x["fundingTime"]) not in seen]
            if not fresh:
                break
            for x in fresh:
                t = int(x["fundingTime"])
                seen.add(t)
                rate = float(x.get("realizedRate") or x.get("fundingRate") or 0.0)
                rows.append((t, rate))
            after = min(int(x["fundingTime"]) for x in d)
            if len(rows) >= max_points:
                break
    rows.sort(key=lambda r: r[0])
    return rows
