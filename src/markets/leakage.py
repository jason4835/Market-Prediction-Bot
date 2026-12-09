from __future__ import annotations

import datetime as dt
import re
from typing import Any

from src.markets.timing import parse_time

_LEAK = re.compile(
    r"\b("
    r"resolved\s+to\s+(?:yes|no)|"
    r"resolved\s+(?:yes|no)|"
    r"settled\s+(?:yes|no)|"
    r"settlement\s+was|"
    r"the\s+outcome\s+was|"
    r"already\s+resolved|"
    r"final\s+(?:score|result)\s+was|"
    r"official\s+result|"
    r"was\s+confirmed\s+to\s+have\s+(?:won|lost)"
    r")\b",
    re.IGNORECASE,
)


def split_by_forecast_time(
    items: list[dict[str, Any]], forecast_time: dt.datetime
) -> dict[str, Any]:
    cutoff = forecast_time.astimezone(dt.UTC)
    kept: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    future: list[dict[str, Any]] = []
    for item in items:
        stamp = parse_time(item.get("published"))
        if stamp is None:
            missing.append(item)
            continue
        if stamp > cutoff:
            future.append(item)
            continue
        kept.append(item)
    return {"kept": kept, "missing": missing, "future": future}


def question_leak_match(question: str) -> str | None:
    found = _LEAK.search(question or "")
    if found is None:
        return None
    return found.group(0)


def audit_question_texts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    flagged = []
    for row in rows:
        match = question_leak_match(str(row.get("question") or ""))
        if match is None:
            continue
        flagged.append(
            {
                "id": str(row.get("id")),
                "question": str(row.get("question") or ""),
                "match": match,
            }
        )
    return {
        "questions_scanned": len(rows),
        "questions_flagged": len(flagged),
        "flagged": flagged,
    }


def audit_cached_articles(
    records: dict[str, Any], forecast_times: dict[str, str]
) -> dict[str, Any]:
    kept = 0
    missing = 0
    future = 0
    kept_after = 0
    audited = 0
    violations = []
    for market_id, payload in records.items():
        if not isinstance(payload, dict):
            continue
        audited += 1
        forecast = parse_time(payload.get("forecast_time") or forecast_times.get(str(market_id)))
        for article in payload.get("articles") or []:
            if not isinstance(article, dict):
                continue
            status = str(article.get("status") or "")
            if status == "missing":
                missing += 1
                continue
            if status == "after":
                future += 1
                continue
            if status != "kept":
                continue
            kept += 1
            stamp = parse_time(article.get("published"))
            if forecast is None or stamp is None or stamp > forecast:
                kept_after += 1
                violations.append(str(market_id))
    return {
        "contracts_audited": audited,
        "articles_kept": kept,
        "articles_dropped_missing_timestamp": missing,
        "articles_dropped_after_forecast": future,
        "kept_articles_failing_time_check": kept_after,
        "violation_ids": sorted(set(violations)),
    }
