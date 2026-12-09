from __future__ import annotations

import json
from typing import Any

from src.markets.leakage import split_by_forecast_time
from src.markets.timing import parse_time


def load_articles(path: Any) -> dict[str, Any]:
    if not path.exists():
        return {"articles": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {"articles": {}}
    payload.setdefault("articles", {})
    return payload


def save_articles(path: Any, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def cache_articles(rows: list[dict[str, Any]], path: Any) -> dict[str, Any]:
    payload = load_articles(path)
    stored = payload["articles"]
    pending = [row for row in rows if str(row["id"]) not in stored]
    print(f"articles cached={len(stored)} to_fetch={len(pending)}", flush=True)
    for index, row in enumerate(pending, start=1):
        stored[str(row["id"])] = _one(row)
        if index % 25 == 0 or index == len(pending):
            save_articles(path, payload)
            print(f"articles fetched={index}/{len(pending)}", flush=True)
    save_articles(path, payload)
    return payload


def kept_briefs(record: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not record:
        return []
    return [
        {"title": str(article.get("title") or ""), "published": article.get("published") or ""}
        for article in record.get("articles") or []
        if article.get("status") == "kept" and article.get("title")
    ]


def brief_text(question: str, articles: list[dict[str, Any]]) -> str:
    from src.research.brief_generator import _deterministic_brief

    brief = _deterministic_brief(question, articles)
    return (
        f"summary: {brief['summary']}\n"
        f"bull: {brief['bull_narrative']}\n"
        f"bear: {brief['bear_narrative']}"
    )


def _one(row: dict[str, Any]) -> dict[str, Any]:
    forecast = parse_time(row.get("forecast_time"))
    question = str(row.get("question") or "")
    articles: list[dict[str, Any]] = []
    error = ""
    if forecast is not None:
        try:
            articles = _retrieve(question, forecast)
        except Exception as exc:
            error = type(exc).__name__
            articles = []
    compact = []
    for article in articles:
        compact.append(
            {
                "title": str(article.get("title") or "")[:240],
                "published": article.get("published") or "",
                "status": article.get("status") or "",
            }
        )
    counts = {"kept": 0, "missing": 0, "after": 0}
    for article in compact:
        status = str(article["status"])
        if status in counts:
            counts[status] += 1
    return {
        "id": str(row.get("id")),
        "forecast_time": row.get("forecast_time"),
        "n_relevant": len(compact),
        "n_kept": counts["kept"],
        "n_missing_timestamp": counts["missing"],
        "n_after_forecast": counts["after"],
        "error": error,
        "articles": compact,
    }


def _retrieve(question: str, forecast: Any) -> list[dict[str, Any]]:
    from src.markets.claude_forecast import _news_url
    from src.research.rss_researcher import fetch_articles

    url = _news_url(question, forecast)
    if not url:
        return []
    found = fetch_articles(question, [url], max_per_feed=20, max_total=20)
    split = split_by_forecast_time(found, forecast)
    rows = []
    for article in split["kept"]:
        stamped = dict(article)
        stamped["status"] = "kept"
        rows.append(stamped)
    for article in split["missing"]:
        stamped = dict(article)
        stamped["status"] = "missing"
        rows.append(stamped)
    for article in split["future"]:
        stamped = dict(article)
        stamped["status"] = "after"
        rows.append(stamped)
    return rows
