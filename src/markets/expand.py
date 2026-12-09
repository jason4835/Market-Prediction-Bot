from __future__ import annotations

import datetime as dt
import json
import logging
from typing import Any

import httpx

from src.markets.balance import balance_additions, stride_rows, study_category, ticker_day
from src.markets.config import MarketStudyConfig
from src.markets.fetch import (
    KALSHI_MARKETS,
    POLY_MARKETS,
    _get,
    _kalshi_candidate,
    _kalshi_price,
    _polymarket_candidate,
    _polymarket_price,
)
from src.markets.timing import parse_time

_EVENTS = "https://api.elections.kalshi.com/trade-api/v2/events"
_SPORTS = {
    "KXNFLGAME",
    "KXNBAGAME",
    "KXMLBGAME",
    "KXNHLGAME",
    "KXNCAAFGAME",
    "KXEPLGAME",
    "KXUFCFIGHT",
    "KXATPMATCH",
}
_WEATHER_LIMIT = 18
_SPORTS_LIMIT = 22
_CRYPTO_LIMIT = 40
_MACRO_LIMIT = 60


def expand_resolved(config: MarketStudyConfig) -> list[dict[str, Any]]:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    existing = _load_rows(config.cache_path)
    for row in existing:
        row["category"] = study_category(str(row["question"]), str(row["id"]))
    known = {str(row["id"]) for row in existing}
    failed_path = config.cache_path.with_name("expand_failed.json")
    failed = set(_load_id_list(failed_path))
    partial_path = config.cache_path.with_name("expand_partial.json")
    priced = _load_rows(partial_path)
    priced = [row for row in priced if str(row["id"]) not in known]
    for row in priced:
        row["category"] = study_category(str(row["question"]), str(row["id"]))
    priced_ids = {str(row["id"]) for row in priced}
    cutoff = dt.datetime.combine(config.training_data_cutoff, dt.time.min, tzinfo=dt.UTC)
    with httpx.Client(
        timeout=30.0,
        headers={"User-Agent": "market-prediction-bot/1.0", "Accept": "application/json"},
        follow_redirects=True,
    ) as client:
        candidates = (
            _kalshi_events(client, config, cutoff)
            + _polymarket_events(client, config, cutoff)
            + _polymarket_search(client, config, cutoff)
        )
        fresh = [
            row
            for row in candidates
            if str(row["id"]) not in known
            and str(row["id"]) not in priced_ids
            and str(row["id"]) not in failed
        ]
        print(f"expand candidates={len(fresh)} already_priced={len(priced)}", flush=True)
        shortlist = _shortlist(existing, priced + fresh, config)
        todo = [
            row
            for row in shortlist
            if str(row["id"]) not in known
            and str(row["id"]) not in priced_ids
            and str(row["id"]) not in failed
        ]
        for index, candidate in enumerate(todo, start=1):
            if candidate["source"] == "kalshi":
                row = _kalshi_price(client, config, candidate)
            else:
                row = _polymarket_price(client, config, candidate)
            if row is None:
                failed.add(str(candidate["id"]))
                if index % 40 == 0:
                    _dump(failed_path, sorted(failed))
                continue
            row["category"] = study_category(str(row["question"]), str(row["id"]))
            priced.append(row)
            priced_ids.add(str(row["id"]))
            if index % 20 == 0:
                _dump(partial_path, priced)
                print(f"expand priced={len(priced)} scanned={index}/{len(todo)}", flush=True)
    _dump(partial_path, priced)
    _dump(failed_path, sorted(failed))
    merged = _finalize(existing, priced, config)
    print(
        f"expand kept={len(merged)} post={_post_count(merged, config)}",
        flush=True,
    )
    return merged


def _shortlist(
    existing: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    config: MarketStudyConfig,
) -> list[dict[str, Any]]:
    post, _gray = _split_existing(existing, config)
    return balance_additions(
        post,
        candidates,
        target=int(config.expand_target * 1.45),
        max_share=config.expand_max_share,
    )


def _finalize(
    existing: list[dict[str, Any]],
    priced: list[dict[str, Any]],
    config: MarketStudyConfig,
) -> list[dict[str, Any]]:
    post, gray = _split_existing(existing, config)
    taken = {" ".join(str(row["question"]).lower().split()) for row in existing}
    novel = [row for row in priced if " ".join(str(row["question"]).lower().split()) not in taken]
    unique = _prefer_volume(novel)
    balanced = balance_additions(
        post,
        unique,
        target=config.expand_target,
        max_share=config.expand_max_share,
    )
    merged = gray + balanced
    merged.sort(key=lambda row: str(row["resolution_time"]))
    return merged


def _prefer_volume(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _keep_highest(rows, lambda row: str(row.get("event_id") or row["id"]))


def _keep_highest(rows: list[dict[str, Any]], key_of: Any) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(key_of(row))
        current = best.get(key)
        if current is None or float(row["volume"]) > float(current["volume"]):
            best[key] = row
    return list(best.values())


def _split_existing(
    rows: list[dict[str, Any]], config: MarketStudyConfig
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    post = []
    gray = []
    for row in rows:
        stamp = parse_time(row.get("resolution_time"))
        if stamp is None:
            continue
        if stamp.date() >= config.training_data_cutoff:
            post.append(row)
        else:
            gray.append(row)
    return post, gray


def _post_count(rows: list[dict[str, Any]], config: MarketStudyConfig) -> int:
    return sum(
        1
        for row in rows
        if (stamp := parse_time(row.get("resolution_time"))) is not None
        and stamp.date() >= config.training_data_cutoff
    )


def _kalshi_events(
    client: httpx.Client, config: MarketStudyConfig, cutoff: dt.datetime
) -> list[dict[str, Any]]:
    found = []
    for series in config.expand_kalshi_series:
        limit = _series_limit(series)
        events = _list_events(client, series, config.expand_kalshi_pages, cutoff.date())
        chosen = _pick_events(events, series, limit, cutoff.date())
        for event in chosen:
            market = _best_market(client, str(event.get("event_ticker") or ""))
            if market is None:
                continue
            candidate = _kalshi_candidate(market, cutoff, config)
            if candidate is None:
                continue
            candidate["category"] = study_category(str(candidate["question"]), str(candidate["id"]))
            found.append(candidate)
        print(f"expand series={series} events={len(chosen)} kept={len(found)}", flush=True)
    return found


def _series_limit(series: str) -> int:
    if series in _SPORTS:
        return _SPORTS_LIMIT
    if series.startswith("KXHIGH"):
        return _WEATHER_LIMIT
    if series in {"KXBTCD", "KXETHD", "KXBTC", "KXETH"}:
        return _CRYPTO_LIMIT
    return _MACRO_LIMIT


def _list_events(
    client: httpx.Client, series: str, max_pages: int, oldest: dt.date
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "series_ticker": series,
        "status": "settled",
        "limit": 200,
        "with_nested_markets": "false",
    }
    rows: list[dict[str, Any]] = []
    page_cap = max_pages * (4 if series in {"KXBTCD", "KXETHD"} else 1)
    for _ in range(page_cap):
        try:
            payload = _get(client, _EVENTS, params)
        except (httpx.HTTPError, RuntimeError):
            break
        if not isinstance(payload, dict):
            break
        batch = payload.get("events") or []
        if not batch:
            break
        rows.extend(batch)
        dated = [ticker_day(str(item.get("event_ticker") or "")) for item in batch]
        valid = [day for day in dated if day is not None]
        cursor = payload.get("cursor")
        if not cursor or (valid and min(valid) < oldest):
            break
        params["cursor"] = cursor
    return rows


def _pick_events(
    events: list[dict[str, Any]], series: str, limit: int, oldest: dt.date
) -> list[dict[str, Any]]:
    eligible = []
    for event in events:
        day = ticker_day(str(event.get("event_ticker") or ""))
        if day is None or day < oldest:
            continue
        eligible.append(event)
    if series in {"KXBTCD", "KXETHD", "KXBTC", "KXETH"}:
        by_day: dict[dt.date, dict[str, Any]] = {}
        for event in eligible:
            day = ticker_day(str(event.get("event_ticker") or ""))
            if day is None:
                continue
            current = by_day.get(day)
            if current is None or str(event.get("event_ticker")) > str(current.get("event_ticker")):
                by_day[day] = event
        eligible = list(by_day.values())
    stamped = []
    for event in eligible:
        day = ticker_day(str(event.get("event_ticker") or ""))
        stamped.append({"resolution_time": day.isoformat() if day else "", "event": event})
    picked = stride_rows(stamped, limit)
    return [row["event"] for row in picked]


def _best_market(client: httpx.Client, event_ticker: str) -> dict[str, Any] | None:
    if not event_ticker:
        return None
    try:
        payload = _get(client, f"{_EVENTS}/{event_ticker}", {"with_nested_markets": "true"})
    except (httpx.HTTPError, RuntimeError):
        return None
    if not isinstance(payload, dict):
        return None
    event = payload.get("event") if isinstance(payload.get("event"), dict) else payload
    markets = event.get("markets") if isinstance(event, dict) else None
    if not markets:
        try:
            listed = _get(client, KALSHI_MARKETS, {"event_ticker": event_ticker, "limit": 200})
        except (httpx.HTTPError, RuntimeError):
            return None
        markets = listed.get("markets") if isinstance(listed, dict) else None
    if not markets:
        return None
    ranked = [
        market
        for market in markets
        if "KXMVE" not in str(market.get("ticker") or "")
        and str(market.get("result") or "").lower() in {"yes", "no"}
    ]
    if not ranked:
        return None
    return max(ranked, key=lambda market: float(market.get("volume_fp") or 0.0))


def _polymarket_events(
    client: httpx.Client, config: MarketStudyConfig, cutoff: dt.datetime
) -> list[dict[str, Any]]:
    found: dict[str, list[dict[str, Any]]] = {}
    month = dt.date(cutoff.year, cutoff.month, 1)
    end = dt.date.today().replace(day=1)
    while month <= end:
        nxt = dt.date(
            month.year + (month.month == 12), 1 if month.month == 12 else month.month + 1, 1
        )
        for page in range(config.expand_polymarket_pages):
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
            except (httpx.HTTPError, RuntimeError):
                break
            rows = payload if isinstance(payload, list) else []
            if not rows:
                break
            for market in rows:
                candidate = _polymarket_candidate(market, cutoff, config)
                if candidate is None:
                    continue
                candidate["category"] = study_category(
                    str(candidate["question"]), str(candidate["id"])
                )
                bucket = found.setdefault(str(candidate["event_id"]), [])
                bucket.append(candidate)
        month = nxt
    chosen = _top_per_event(found, 4)
    print(f"expand polymarket={len(chosen)}", flush=True)
    return chosen


def _polymarket_search(
    client: httpx.Client, config: MarketStudyConfig, cutoff: dt.datetime
) -> list[dict[str, Any]]:
    found: dict[str, list[dict[str, Any]]] = {}
    queries = (
        "bitcoin",
        "ethereum",
        "fed funds",
        "inflation cpi",
        "oscar",
        "unemployment",
        "recession",
        "senate",
    )
    for query in queries:
        try:
            payload = _get(
                client,
                "https://gamma-api.polymarket.com/public-search",
                {"q": query, "limit_per_type": 8},
            )
        except (httpx.HTTPError, RuntimeError):
            continue
        events = payload.get("events") if isinstance(payload, dict) else None
        if not events:
            continue
        for event in events:
            if not isinstance(event, dict):
                continue
            event_id = str(event.get("id") or "")
            for market in event.get("markets") or []:
                if not isinstance(market, dict):
                    continue
                stamped = dict(market)
                if event_id and not stamped.get("events"):
                    stamped["events"] = [{"id": event_id}]
                candidate = _polymarket_candidate(stamped, cutoff, config)
                if candidate is None:
                    continue
                candidate["category"] = study_category(
                    str(candidate["question"]), str(candidate["id"])
                )
                found.setdefault(str(candidate["event_id"]), []).append(candidate)
    chosen = _top_per_event(found, 4)
    print(f"expand polymarket_search={len(chosen)}", flush=True)
    return chosen


def _top_per_event(found: dict[str, list[dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
    chosen = []
    for bucket in found.values():
        ordered = sorted(bucket, key=lambda row: float(row["volume"]), reverse=True)
        chosen.extend(ordered[:limit])
    return chosen


def _load_id_list(path: Any) -> list[str]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [str(item) for item in payload]
    return []


def _load_rows(path: Any) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload) if isinstance(payload, list) else []


def _dump(path: Any, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value: Any) -> str:
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    raise TypeError(type(value).__name__)
