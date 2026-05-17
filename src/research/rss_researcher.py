from __future__ import annotations

import re
from typing import Iterable

import feedparser

from src.utils.logging import get_logger

log = get_logger(__name__)

_STOPWORDS = {
    # Articles / connectives
    "the", "a", "an", "to", "of", "in", "on", "at", "by", "for", "and", "or",
    "is", "are", "be", "will", "would", "next", "this", "that", "with", "from",
    "have", "has", "had", "but", "not", "any", "all", "into", "than", "then",
    # Modal verbs (these were the real culprits — "may", "could", "might"
    # caused soccer articles to match an Iran market on the word "may")
    "may", "can", "could", "should", "might", "must", "shall",
    # Calendar terms — months show up as both proper nouns in markets and as
    # incidental words in articles ("by May 31, 2026")
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    # Generic prediction-market phrasing
    "will", "does", "did", "win", "won", "lose", "lost", "above", "below",
    "before", "after", "between", "during", "year", "years", "day", "days",
    "month", "months", "week", "weeks", "deal", "deals", "match", "matches",
    "end", "high", "low", "new", "old", "still", "again",
}
_WORD_RE = re.compile(r"[A-Za-z0-9$%]+")

# Month words we never want to count as proper-noun signals.
_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _WORD_RE.findall(text or "")
        if len(t) > 2 and t.lower() not in _STOPWORDS
    }


def _proper_nouns(text: str) -> set[str]:
    """Extract strong topical signals from the market question.

    A "proper noun" here is any word ≥3 chars that's Capitalized in the
    original text AND isn't the sentence-starting word AND isn't a month
    name. We use these as the primary relevance filter — an article must
    contain at least one proper noun (case-insensitive) to be considered
    related to the market.
    """
    raw_tokens = _WORD_RE.findall(text or "")
    if not raw_tokens:
        return set()
    out: set[str] = set()
    for i, tok in enumerate(raw_tokens):
        if len(tok) < 3:
            continue
        # Skip the sentence-starting word — it's often capitalized but generic
        # ("Will the Fed cut rates?" → "Will" isn't a proper noun).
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
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def fetch_articles(
    market_question: str, feeds: Iterable[str], max_per_feed: int = 15, max_total: int = 25
) -> list[dict]:
    """Pull recent items from RSS feeds, keyword-match to the market question.

    Matching rules (in order of priority):
      1. If the market question has at least one proper noun (capitalized
         topical word — "Iran", "Fed", "Bitcoin"...), an article must
         contain at least one of those proper nouns. This is strict on
         purpose — a single weak token overlap caused unrelated soccer
         articles to match Iran-policy markets.
      2. Otherwise (no proper nouns at all in the question), fall back to
         a 2-token overlap minimum on regular keywords.
    """
    needles = _tokens(market_question)
    proper = _proper_nouns(market_question)
    if not needles and not proper:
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
            else:
                if len(overlap) < 2:
                    continue
            score = (len(proper_overlap) * 3) + len(overlap)
            matches.append(
                {
                    "title": title,
                    "link": link,
                    "summary": summary,
                    "published": published,
                    "source": parsed.feed.get("title", feed_url) if hasattr(parsed, "feed") else feed_url,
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
