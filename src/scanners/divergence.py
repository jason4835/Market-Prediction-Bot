from __future__ import annotations

import re
from itertools import combinations

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models import BotSettings, Market, MarketDivergence
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)
_STOP = {
    "will",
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
    "win",
    "before",
    "after",
    "than",
    "this",
    "that",
    "with",
    "have",
    "next",
    "any",
    "all",
}
_WORD = re.compile("[a-z0-9$]+")
_DATE = re.compile("\\b(20\\d\\d|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\\d{1,2})\\b")


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if len(w) > 2 and w not in _STOP}


def _similarity(a: str, b: str) -> float:
    ta, tb = (_tokens(a), _tokens(b))
    if not ta or not tb:
        return 0.0
    inter = ta & tb
    union = ta | tb
    jacc = len(inter) / len(union)
    dates_a = set(_DATE.findall(a.lower()))
    dates_b = set(_DATE.findall(b.lower()))
    if dates_a and dates_b and dates_a & dates_b:
        jacc = min(1.0, jacc + 0.15)
    return jacc


def detect_divergences(db: Session, *, similarity_threshold: float = 0.55) -> int:
    s = db.scalar(select(BotSettings).limit(1))
    min_gap = float(s.divergence_min_gap) if s else 0.05
    markets = list(db.scalars(select(Market)).all())
    by_source: dict[str, list[Market]] = {}
    for m in markets:
        by_source.setdefault(m.source, []).append(m)
    sources = list(by_source.keys())
    recorded = 0
    seen_pairs: set[tuple[int, int]] = set()
    db.query(MarketDivergence).delete()
    db.commit()
    for src_a, src_b in combinations(sources, 2):
        for ma in by_source[src_a]:
            for mb in by_source[src_b]:
                key = tuple(sorted((ma.id, mb.id)))
                if key in seen_pairs:
                    continue
                sim = _similarity(ma.question, mb.question)
                if sim < similarity_threshold:
                    continue
                gap = abs(float(ma.yes_price) - float(mb.yes_price))
                if gap < min_gap:
                    continue
                seen_pairs.add(key)
                cheaper = ma.source if ma.yes_price <= mb.yes_price else mb.source
                db.add(
                    MarketDivergence(
                        market_a_id=ma.id,
                        market_b_id=mb.id,
                        source_a=ma.source,
                        source_b=mb.source,
                        question_a=ma.question,
                        question_b=mb.question,
                        yes_price_a=float(ma.yes_price),
                        yes_price_b=float(mb.yes_price),
                        gap=gap,
                        similarity=sim,
                        cheaper_source=cheaper,
                        detected_at=local_now(),
                    )
                )
                recorded += 1
    db.commit()
    if recorded:
        log.info(
            "Divergence scan: %d cross-platform gaps >= %.2f recorded",
            recorded,
            min_gap,
        )
    return recorded


def diverging_market_ids(db: Session) -> set[int]:
    rows = db.execute(select(MarketDivergence.market_a_id, MarketDivergence.market_b_id)).all()
    out: set[int] = set()
    for a, b in rows:
        out.add(int(a))
        out.add(int(b))
    return out
