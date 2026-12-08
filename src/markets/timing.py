from __future__ import annotations

import datetime as dt
from email.utils import parsedate_to_datetime
from typing import Any


def parse_time(value: Any) -> dt.datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(float(value), tz=dt.UTC)
    text = str(value).strip()
    if ("," in text and "GMT" in text) or text.endswith(" UTC") or text.endswith("UTC"):
        try:
            parsed = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.UTC)
            return parsed.astimezone(dt.UTC)
    text = text.replace("Z", "+00:00")
    if " " in text and "T" not in text:
        text = text.replace(" ", "T", 1)
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(dt.UTC)


def published_before(
    items: list[dict[str, Any]], forecast_time: dt.datetime
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    cutoff = forecast_time.astimezone(dt.UTC)
    for item in items:
        stamp = parse_time(item.get("published"))
        if stamp is None:
            continue
        if stamp <= cutoff:
            kept.append(item)
    return kept


def price_asof(
    points: list[dict[str, Any]],
    forecast_time: dt.datetime,
    max_age: dt.timedelta,
) -> dict[str, Any] | None:
    cutoff = forecast_time.astimezone(dt.UTC)
    eligible: list[tuple[dt.datetime, dict[str, Any]]] = []
    for point in points:
        stamp = parse_time(point.get("t"))
        if stamp is None or stamp > cutoff:
            continue
        if cutoff - stamp > max_age:
            continue
        eligible.append((stamp, point))
    if not eligible:
        return None
    eligible.sort(key=lambda row: row[0])
    return eligible[-1][1]
