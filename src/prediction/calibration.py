from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models import BotSettings, PredictionResult


@dataclass
class ShrinkResult:
    effective_probability: float
    trust_weight: float
    raw_probability: float
    market_probability: float
    n_resolved: int
    category_brier: float


def _outcome_value(side: str) -> float:
    return 1.0 if side == "YES" else 0.0


def _category_stats(db: Session, category: str) -> tuple[int, float]:
    rows = list(
        db.scalars(select(PredictionResult).where(PredictionResult.category == category)).all()
    )
    n = len(rows)
    if n == 0:
        return (0, 0.25)
    brier = (
        sum((r.predicted_probability - _outcome_value(r.resolved_outcome)) ** 2 for r in rows) / n
    )
    return (n, brier)


def _settings(db: Session) -> BotSettings:
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        row = BotSettings()
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def compute_trust_weight(
    *,
    category: str,
    confidence: float,
    n_resolved: int,
    category_brier: float,
    base_trust: float,
    max_trust: float,
    sample_k: float,
) -> float:
    sample_factor = n_resolved / (n_resolved + max(1.0, sample_k))
    skill = (0.25 - category_brier) / (0.25 - 0.1)
    skill = max(0.0, min(1.0, skill))
    category_trust = base_trust + (max_trust - base_trust) * sample_factor * skill
    confidence_factor = 0.5 + 0.5 * max(0.0, min(1.0, confidence))
    w = category_trust * confidence_factor
    return max(0.0, min(max_trust, w))


def shrink_probability(
    db: Session,
    *,
    category: str,
    raw_probability: float,
    market_probability: float,
    confidence: float,
) -> ShrinkResult:
    s = _settings(db)
    n, brier = _category_stats(db, category or "other")
    w = compute_trust_weight(
        category=category or "other",
        confidence=confidence,
        n_resolved=n,
        category_brier=brier,
        base_trust=float(s.base_trust_weight),
        max_trust=float(s.max_trust_weight),
        sample_k=float(s.trust_sample_k),
    )
    p_used = w * raw_probability + (1.0 - w) * market_probability
    p_used = max(0.0, min(1.0, p_used))
    return ShrinkResult(
        effective_probability=p_used,
        trust_weight=w,
        raw_probability=raw_probability,
        market_probability=market_probability,
        n_resolved=n,
        category_brier=brier,
    )
