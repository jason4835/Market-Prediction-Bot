from __future__ import annotations

import re
from collections.abc import Iterable

import feedparser

from src.utils.logging import get_logger

log = get_logger(__name__)
_STOPWORDS = {
    "the",
    "a",
    "an",
    "to",
    "of",
    "in",
    "on",
    "at",
    "by",
    "for",
    "and",
    "or",
    "is",
    "are",
    "be",
    "will",
    "would",
    "next",
    "this",
    "that",
    "with",
    "from",
    "have",
    "has",
    "had",
    "but",
    "not",
    "any",
    "all",
    "into",
    "than",
    "then",
    "may",
    "can",
    "could",
    "should",
    "might",
    "must",
    "shall",
    "january",
    "february",
    "march",
    "april",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "does",
    "did",
    "win",
    "won",
    "lose",
    "lost",
    "above",
    "below",
    "before",
    "after",
    "between",
    "during",
    "year",
    "years",
    "day",
    "days",
    "month",
    "months",
    "week",
    "weeks",
    "deal",
    "deals",
    "match",
    "matches",
    "end",
    "high",
    "low",
    "new",
    "old",
    "still",
    "again",
}
_WORD_RE = re.compile("[A-Za-z0-9$%]+")
_MONTHS = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _WORD_RE.findall(text or "")
        if len(t) > 2 and t.lower() not in _STOPWORDS
    }


def _proper_nouns(text: str) -> set[str]:
    raw_tokens = _WORD_RE.findall(text or "")
    if not raw_tokens:
        return set()
    out: set[str] = set()
    for i, tok in enumerate(raw_tokens):
        if len(tok) < 3:
            continue
        if i == 0:
            continue
        if not tok[0].isupper():
            continue
        low = tok.lower()
        if low in _MONTHS:
            continue
        out.add(low)
    return out


def _sanitize(text: str, limit: int = 600) -> str:
    if not text:
        return ""
    text = re.sub("[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]", "", text)
    text = re.sub("\\s+", " ", text).strip()
    return text[:limit]


def fetch_articles(
    market_question: str,
    feeds: Iterable[str],
    max_per_feed: int = 15,
    max_total: int = 25,
) -> list[dict]:
    needles = _tokens(market_question)
    proper = _proper_nouns(market_question)
    if not needles and (not proper):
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
            proper_overlap = proper & hay
            if proper:
                if not proper_overlap:
                    continue
            elif len(overlap) < 2:
                continue
            score = len(proper_overlap) * 3 + len(overlap)
            matches.append(
                {
                    "title": title,
                    "link": link,
                    "summary": summary,
                    "published": published,
                    "source": parsed.feed.get("title", feed_url)
                    if hasattr(parsed, "feed")
                    else feed_url,
                    "score": score,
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
