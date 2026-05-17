"""Source attribution: upsert ResearchSource rows and persist SourceMention
rows tying each article used in a brief back to its source.
"""

from __future__ import annotations

from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models import Market, ResearchBrief, ResearchSource, SourceMention
from src.utils.logging import get_logger

log = get_logger(__name__)


def _domain_of(url: str) -> str:
    if not url:
        return ""
    try:
        p = urlparse(url)
        host = (p.netloc or "").lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _source_type_for(article: dict) -> str:
    src = (article.get("source") or "").lower()
    if "espn" in src:
        return "espn"
    return "rss"


def _upsert_source(db: Session, name: str, url: str, source_type: str, category: str) -> ResearchSource:
    existing = db.scalar(select(ResearchSource).where(ResearchSource.url == url))
    if existing is not None:
        # Update display name / category if better signal becomes available.
        if name and existing.name != name:
            existing.name = name
        if category and category != "other" and existing.category != category:
            existing.category = category
        return existing
    row = ResearchSource(name=name or url, url=url, source_type=source_type, category=category or "other")
    db.add(row)
    db.flush()
    return row


def persist_mentions(db: Session, market: Market, brief: ResearchBrief, articles: list[dict]) -> int:
    """Walk the articles used in a brief, upsert their sources, and create
    a SourceMention row per article. Returns the number of mentions
    created.
    """
    if not articles:
        return 0
    created = 0
    for art in articles:
        # Derive a stable source URL — prefer the publisher domain over the
        # specific article URL so all stories from "reuters.com" roll up.
        article_url = (art.get("link") or "").strip()
        domain = _domain_of(article_url)
        if domain:
            source_url = f"https://{domain}/"
            source_name = art.get("source") or domain
        else:
            # ESPN-style synthesized articles (no link) — bucket by source label
            label = art.get("source") or "unknown"
            source_url = f"label://{label}"
            source_name = label
        try:
            source = _upsert_source(
                db,
                name=source_name,
                url=source_url,
                source_type=_source_type_for(art),
                category=market.category or "other",
            )
            db.add(
                SourceMention(
                    source_id=source.id,
                    market_id=market.id,
                    research_brief_id=brief.id,
                    article_title=(art.get("title") or "")[:1000],
                    article_url=article_url[:512],
                    article_published_at=(art.get("published") or "")[:64],
                    relevance_score=float(art.get("score") or 0.0),
                )
            )
            created += 1
        except Exception as exc:
            log.debug("Failed to persist source mention: %s", exc)
    db.commit()
    return created
