from __future__ import annotations

import re
from typing import Iterable

import feedparser

from src.utils.logging import get_logger

log = get_logger(__name__)

_STOPWORDS = {
    "the", "a", "an", "to", "of", "in", "on", "at", "by", "for", "and", "or",
    "is", "are", "be", "will", "would", "next", "this", "that", "with",
}
_WORD_RE = re.compile(r"[A-Za-z0-9$%]+")


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _WORD_RE.findall(text or "")
        if len(t) > 2 and t.lower() not in _STOPWORDS
    }


def _sanitize(text: str, limit: int = 600) -> str:
    if not text:
        return ""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def fetch_articles(
    market_question: str, feeds: Iterable[str], max_per_feed: int = 15, max_total: int = 25
) -> list[dict]:
    """Pull recent items from RSS feeds, keyword-match to the market question.

    Returned text is wrapped in <untrusted> when passed to the LLM downstream.
    """
    needles = _tokens(market_question)
    if not needles:
        return []

    matches: list[dict] = []
    for feed_url in feeds:
        try:
            parsed = feedparser.parse(feed_url)
        except Exception as exc:
            log.warning("RSS parse failed for %s: %s", feed_url, exc)
            continue

        for entry in (parsed.entries or [])[:max_per_feed]:
            title = _sanitize(getattr(entry, "title", ""), 250)
            summary = _sanitize(getattr(entry, "summary", ""), 600)
            link = getattr(entry, "link", "")
            published = getattr(entry, "published", "") or getattr(entry, "updated", "")
            hay = _tokens(f"{title} {summary}")
            overlap = needles & hay
            if not overlap:
                continue
            matches.append(
                {
                    "title": title,
                    "link": link,
                    "summary": summary,
                    "published": published,
                    "source": parsed.feed.get("title", feed_url) if hasattr(parsed, "feed") else feed_url,
                    "score": len(overlap),
                }
            )

    matches.sort(key=lambda m: m["score"], reverse=True)
    return matches[:max_total]


def wrap_untrusted(articles: list[dict]) -> str:
    if not articles:
        return "<untrusted>(no relevant articles found)</untrusted>"
    parts = []
    for a in articles:
        parts.append(
            f"- TITLE: {a['title']}\n  SOURCE: {a['source']}\n  PUBLISHED: {a['published']}\n  SUMMARY: {a['summary']}"
        )
    body = "\n".join(parts)
    return f"<untrusted>\n{body}\n</untrusted>"
