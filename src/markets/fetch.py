from __future__ import annotations

import datetime as dt
import json
import time
from typing import Any

import httpx

from src.markets.config import MarketStudyConfig
from src.markets.timing import parse_time, price_asof
from src.research.category import classify_market

KALSHI_MARKETS = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_CANDLES = (
    "https://api.elections.kalshi.com/trade-api/v2/series/{series}/markets/{ticker}/candlesticks"
)
POLY_MARKETS = "https://gamma-api.polymarket.com/markets"
POLY_HISTORY = "https://clob.polymarket.com/prices-history"
HEADERS = {"User-Agent": "market-prediction-bot/1.0", "Accept": "application/json"}


def fetch_resolved(config: MarketStudyConfig) -> list[dict[str, Any]]:
    cutoff = dt.datetime.combine(config.reliable_knowledge_cutoff, dt.time.min, tzinfo=dt.UTC)
    with httpx.Client(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
        candidates = _kalshi_candidates(client, config, cutoff) + _polymarket_candidates(
            client, config, cutoff
        )
        chosen = _cap_by_category(candidates, config.max_per_category)
        rows = []
        for candidate in chosen:
            row = _attach_price(client, config, candidate)
            if row is not None:
                rows.append(row)
    rows.sort(key=lambda row: row["resolution_time"])
    return rows


def _get(client: httpx.Client, url: str, params: dict[str, Any]) -> dict[str, Any] | list[Any]:
    for attempt in range(4):
        response = client.get(url, params=params)
        if response.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        response.raise_for_status()
        payload = response.json()
        return payload
    raise RuntimeError(f"rate limited: {url}")


def _kalshi_candidates(
    client: httpx.Client, config: MarketStudyConfig, cutoff: dt.datetime
) -> list[dict[str, Any]]:
    by_event: dict[str, dict[str, Any]] = {}
    for series in config.kalshi_series:
        params: dict[str, Any] = {
            "status": "settled",
            "limit": config.kalshi_page_size,
            "series_ticker": series,
        }
        for _ in range(config.kalshi_pages):
            try:
                payload = _get(client, KALSHI_MARKETS, params)
            except httpx.HTTPError:
                break
            if not isinstance(payload, dict):
                break
            markets = payload.get("markets") or []
            if not markets:
                break
            stop = False
            for market in markets:
                row = _kalshi_candidate(market, cutoff, config)
                if row is None:
                    resolution = parse_time(market.get("close_time"))
                    if resolution is not None and resolution < cutoff:
                        stop = True
                    continue
                current = by_event.get(row["event_id"])
                if current is None or row["volume"] > current["volume"]:
                    by_event[row["event_id"]] = row
            if stop:
                break
            cursor = payload.get("cursor")
            if not cursor:
                break
            params["cursor"] = cursor
    return list(by_event.values())


def _kalshi_candidate(
    market: dict[str, Any], cutoff: dt.datetime, config: MarketStudyConfig
) -> dict[str, Any] | None:
    ticker = str(market.get("ticker") or "")
    if not ticker or "KXMVE" in ticker:
        return None
    result = str(market.get("result") or "").lower()
    if result not in {"yes", "no"}:
        return None
    resolution = parse_time(market.get("settlement_ts") or market.get("close_time"))
    if resolution is None or resolution < cutoff:
        return None
    volume = _float(market.get("volume_fp"))
    if volume < config.min_volume:
        return None
    question = str(market.get("title") or "").strip()
    if not question:
        return None
    forecast = resolution - dt.timedelta(hours=config.horizon_hours)
    opened = parse_time(market.get("open_time"))
    if opened is not None and forecast < opened:
        return None
    event = str(market.get("event_ticker") or ticker)
    series = event.rsplit("-", 1)[0] if "-" in event else ticker.split("-", 1)[0]
    return {
        "source": "kalshi",
        "id": ticker,
        "event_id": event,
        "series": series,
        "question": question,
        "category": classify_market(question),
        "resolution_time": resolution,
        "forecast_time": forecast,
        "volume": volume,
        "outcome": 1 if result == "yes" else 0,
        "fee_multiplier": config.kalshi_taker_multiplier,
    }


def _attach_price(
    client: httpx.Client, config: MarketStudyConfig, candidate: dict[str, Any]
) -> dict[str, Any] | None:
    if candidate["source"] == "kalshi":
        return _kalshi_price(client, config, candidate)
    return _polymarket_price(client, config, candidate)


def _kalshi_price(
    client: httpx.Client, config: MarketStudyConfig, candidate: dict[str, Any]
) -> dict[str, Any] | None:
    forecast = candidate["forecast_time"]
    start = forecast - dt.timedelta(hours=config.max_price_age_hours)
    try:
        payload = _get(
            client,
            KALSHI_CANDLES.format(series=candidate["series"], ticker=candidate["id"]),
            {
                "period_interval": 60,
                "start_ts": int(start.timestamp()),
                "end_ts": int(forecast.timestamp()),
            },
        )
    except httpx.HTTPError:
        return None
    if not isinstance(payload, dict):
        return None
    points = []
    for candle in payload.get("candlesticks") or []:
        points.append(
            {
                "t": candle.get("end_period_ts"),
                "price": _float((candle.get("price") or {}).get("close_dollars")),
                "bid": _float((candle.get("yes_bid") or {}).get("close_dollars")),
                "ask": _float((candle.get("yes_ask") or {}).get("close_dollars")),
            }
        )
    return _finish(candidate, points, config, None)


def _finish(
    candidate: dict[str, Any],
    points: list[dict[str, Any]],
    config: MarketStudyConfig,
    forced_source: str | None,
) -> dict[str, Any] | None:
    forecast = candidate["forecast_time"]
    chosen = price_asof(points, forecast, dt.timedelta(hours=config.max_price_age_hours))
    if chosen is None:
        return None
    quote = _executable_quote(
        float(chosen["price"]), float(chosen.get("bid") or 0), float(chosen.get("ask") or 0), config
    )
    if quote is None and forced_source == "trade_plus_assumed_spread":
        return None
    if quote is None:
        return None
    yes_price, bid, ask, price_source = quote
    if forced_source:
        price_source = forced_source
    stamp = parse_time(chosen.get("t"))
    if stamp is None:
        return None
    resolution = candidate["resolution_time"]
    finished = {
        "source": candidate["source"],
        "id": candidate["id"],
        "question": candidate["question"],
        "category": candidate["category"],
        "resolution_time": resolution.isoformat(),
        "forecast_time": forecast.isoformat(),
        "price_time": stamp.isoformat() if stamp else "",
        "yes_price": yes_price,
        "yes_bid": bid,
        "yes_ask": ask,
        "price_source": price_source,
        "volume": candidate["volume"],
        "outcome": candidate["outcome"],
        "fee_multiplier": candidate["fee_multiplier"],
    }
    if candidate.get("event_id"):
        finished["event_id"] = candidate["event_id"]
    return finished


def _polymarket_candidates(
    client: httpx.Client, config: MarketStudyConfig, cutoff: dt.datetime
) -> list[dict[str, Any]]:
    by_event: dict[str, dict[str, Any]] = {}
    month = dt.date(cutoff.year, cutoff.month, 1)
    end = dt.date.today().replace(day=1)
    while month <= end:
        nxt = dt.date(
            month.year + (month.month == 12), 1 if month.month == 12 else month.month + 1, 1
        )
        for page in range(config.polymarket_pages_per_month):
            try:
                payload = _get(
                    client,
                    POLY_MARKETS,
                    {
                        "closed": "true",
                        "limit": config.polymarket_page_size,
                        "offset": page * config.polymarket_page_size,
                        "end_date_min": month.isoformat(),
                        "end_date_max": nxt.isoformat(),
                    },
                )
            except httpx.HTTPError:
                break
            rows = payload if isinstance(payload, list) else []
            if not rows:
                break
            for market in rows:
                row = _polymarket_candidate(market, cutoff, config)
                if row is None:
                    continue
                current = by_event.get(row["event_id"])
                if current is None or row["volume"] > current["volume"]:
                    by_event[row["event_id"]] = row
        month = nxt
    return list(by_event.values())


def _polymarket_candidate(
    market: dict[str, Any], cutoff: dt.datetime, config: MarketStudyConfig
) -> dict[str, Any] | None:
    if str(market.get("umaResolutionStatus") or "") != "resolved":
        return None
    resolution = parse_time(market.get("closedTime") or market.get("endDate"))
    if resolution is None or resolution < cutoff:
        return None
    question = str(market.get("question") or "").strip()
    if not question:
        return None
    outcomes = _json_list(market.get("outcomes"))
    final_prices = _json_list(market.get("outcomePrices"))
    tokens = _json_list(market.get("clobTokenIds"))
    if len(outcomes) != 2 or len(final_prices) != 2 or len(tokens) != 2:
        return None
    yes_index = _yes_index(outcomes)
    if yes_index is None:
        return None
    try:
        settled = float(final_prices[yes_index])
    except (TypeError, ValueError):
        return None
    if settled >= 0.99:
        outcome = 1
    elif settled <= 0.01:
        outcome = 0
    else:
        return None
    volume = _float(market.get("volume"))
    if volume < config.min_volume:
        return None
    forecast = resolution - dt.timedelta(hours=config.horizon_hours)
    events = market.get("events") or []
    event_id = (
        str(events[0].get("id"))
        if events and isinstance(events[0], dict)
        else str(market.get("id"))
    )
    return {
        "source": "polymarket",
        "id": str(market.get("id")),
        "event_id": "poly:" + event_id,
        "token": str(tokens[yes_index]),
        "question": question,
        "category": classify_market(question),
        "resolution_time": resolution,
        "forecast_time": forecast,
        "volume": volume,
        "outcome": outcome,
        "fee_multiplier": config.polymarket_fee_rate,
    }


def _polymarket_price(
    client: httpx.Client, config: MarketStudyConfig, candidate: dict[str, Any]
) -> dict[str, Any] | None:
    forecast = candidate["forecast_time"]
    start = forecast - dt.timedelta(hours=config.max_price_age_hours)
    try:
        payload = _get(
            client,
            POLY_HISTORY,
            {
                "market": candidate["token"],
                "startTs": int(start.timestamp()),
                "endTs": int(forecast.timestamp()),
                "fidelity": 60,
            },
        )
    except httpx.HTTPError:
        return None
    if not isinstance(payload, dict):
        return None
    points = [
        {"t": point.get("t"), "price": _float(point.get("p")), "bid": 0.0, "ask": 0.0}
        for point in payload.get("history") or []
    ]
    half = config.assumed_half_spread
    adjusted = []
    for point in points:
        trade = float(point["price"])
        point = dict(point)
        point["bid"] = max(0.01, trade - half)
        point["ask"] = min(0.99, trade + half)
        adjusted.append(point)
    return _finish(candidate, adjusted, config, "trade_plus_assumed_spread")


def _cap_by_category(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["category"]), []).append(row)
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for group in groups.values():
        group.sort(key=lambda row: row["resolution_time"])
        if len(group) <= limit:
            picked = group
        else:
            step = len(group) / limit
            picked = [group[min(len(group) - 1, int(index * step))] for index in range(limit)]
        for row in picked:
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            chosen.append(row)
    return chosen


def _executable_quote(
    trade: float, bid: float, ask: float, config: MarketStudyConfig
) -> tuple[float, float, float, str] | None:
    if 0.0 < bid < ask < 1.0 and (ask - bid) <= config.max_spread:
        mid = (bid + ask) / 2.0
        if config.min_yes_price <= mid <= config.max_yes_price:
            return mid, bid, ask, "bid_ask_mid"
    if config.min_yes_price <= trade <= config.max_yes_price:
        half = config.assumed_half_spread
        synthetic_bid = max(0.01, trade - half)
        synthetic_ask = min(0.99, trade + half)
        if synthetic_ask - synthetic_bid <= config.max_spread:
            return trade, synthetic_bid, synthetic_ask, "trade"
    return None


def _yes_index(outcomes: list[Any]) -> int | None:
    for index, name in enumerate(outcomes):
        if str(name).strip().lower() == "yes":
            return index
    return None


def _json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _float(value: Any) -> float:
    try:
        if value is None or value == "":
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0
