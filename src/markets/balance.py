from __future__ import annotations

import datetime as dt
import re
from typing import Any

from src.research.category import classify_market

_MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_DAY = re.compile(r"(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(\d{2})")
_MONTH = re.compile(r"(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(?!\d)")
_SERIES_CATEGORY = {
    "KXNFLGAME": "sports",
    "KXNBAGAME": "sports",
    "KXMLBGAME": "sports",
    "KXNHLGAME": "sports",
    "KXNCAAFGAME": "sports",
    "KXNCAAMBGAME": "sports",
    "KXEPLGAME": "sports",
    "KXUFCFIGHT": "sports",
    "KXATPMATCH": "sports",
    "KXWTAMATCH": "sports",
    "KXBTCD": "crypto",
    "KXETHD": "crypto",
    "KXBTC": "crypto",
    "KXETH": "crypto",
    "KXFEDDECISION": "macro",
    "KXCPI": "macro",
    "KXCPIYOY": "macro",
    "KXCPICOREYOY": "macro",
    "KXU3": "macro",
    "KXGDP": "macro",
    "KXPAYROLLS": "macro",
    "KXPCECORE": "macro",
    "KXRATECUT": "macro",
    "KXINX": "macro",
    "KXINXU": "macro",
    "KXNASDAQ100": "macro",
    "KXNASDAQ100U": "macro",
}


def ticker_day(text: str) -> dt.date | None:
    upper = text.upper()
    match = _DAY.search(upper)
    if match is not None:
        return _date(int(match.group(1)), match.group(2), int(match.group(3)))
    match = _MONTH.search(upper)
    if match is None:
        return None
    return _date(int(match.group(1)), match.group(2), 15)


def _date(year_two: int, month_name: str, day: int) -> dt.date | None:
    try:
        return dt.date(2000 + year_two, _MONTHS[month_name], day)
    except ValueError:
        return None


def series_of(market_id: str) -> str:
    return str(market_id).split("-", 1)[0].upper()


def study_category(question: str, market_id: str) -> str:
    series = series_of(market_id)
    if series.startswith("KXHIGH"):
        return "weather"
    mapped = _SERIES_CATEGORY.get(series)
    if mapped is not None:
        return mapped
    return classify_market(question)


def stride_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    ordered = sorted(
        rows, key=lambda row: str(row.get("resolution_time") or row.get("forecast_time") or "")
    )
    if limit <= 0 or not ordered:
        return []
    if len(ordered) <= limit:
        return ordered
    step = len(ordered) / limit
    return [ordered[min(len(ordered) - 1, int(index * step))] for index in range(limit)]


def addition_counts(
    existing_counts: dict[str, int],
    supply: dict[str, int],
    target: int,
    max_share: float,
) -> dict[str, int]:
    counts = {name: int(value) for name, value in existing_counts.items()}
    added = {name: 0 for name in supply}
    total = sum(counts.values())
    cap = max(1, int(target * max_share))
    while total < target:
        eligible = [
            name
            for name, available in supply.items()
            if added.get(name, 0) < available and counts.get(name, 0) < cap
        ]
        if not eligible:
            break
        eligible.sort(key=lambda name: (counts.get(name, 0), name))
        pick = eligible[0]
        added[pick] = added.get(pick, 0) + 1
        counts[pick] = counts.get(pick, 0) + 1
        total += 1
    return added


def enforce_share(
    rows: list[dict[str, Any]],
    protected_ids: set[str],
    max_share: float,
) -> list[dict[str, Any]]:
    chosen = [dict(row) for row in rows]
    while len(chosen) > 1:
        counts: dict[str, int] = {}
        for row in chosen:
            counts[str(row["category"])] = counts.get(str(row["category"]), 0) + 1
        name = max(counts, key=lambda item: (counts[item], item))
        if counts[name] / len(chosen) <= max_share + 1e-12:
            break
        removable = [
            index
            for index, row in enumerate(chosen)
            if str(row["category"]) == name and str(row["id"]) not in protected_ids
        ]
        if not removable:
            break
        del chosen[removable[-1]]
    return chosen


def balance_additions(
    existing: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    target: int,
    max_share: float,
) -> list[dict[str, Any]]:
    protected = {str(row["id"]) for row in existing}
    pools: dict[str, list[dict[str, Any]]] = {}
    seen = set(protected)
    for row in candidates:
        market_id = str(row["id"])
        if market_id in seen:
            continue
        seen.add(market_id)
        pools.setdefault(str(row["category"]), []).append(row)
    existing_counts: dict[str, int] = {}
    for row in existing:
        existing_counts[str(row["category"])] = existing_counts.get(str(row["category"]), 0) + 1
    supply = {name: len(pool) for name, pool in pools.items()}
    wanted = addition_counts(existing_counts, supply, target, max_share)
    chosen = [dict(row) for row in existing]
    for name, count in wanted.items():
        chosen.extend(stride_rows(pools.get(name, []), count))
    return enforce_share(chosen, protected, max_share)
