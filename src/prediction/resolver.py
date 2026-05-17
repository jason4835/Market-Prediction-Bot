"""Resolve predictions to outcomes and roll up source performance.

When a market expires or a paper trade closes, we infer the winning side
from the final/last-known YES price (>= 0.50 → YES, < 0.50 → NO) and
create one `PredictionResult` row per Prediction (dedup on prediction_id).
We then walk the brief's SourceMention rows and update SourcePerformance
aggregates for each source involved.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.models import (
    Market,
    PaperTrade,
    Prediction,
    PredictionResult,
    ResearchBrief,
    SourceMention,
    SourcePerformance,
)
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)


def _winning_side(final_yes_price: float) -> str:
    return "YES" if final_yes_price >= 0.50 else "NO"


def _outcome_value(side: str) -> float:
    """Map winning side to the binary outcome on the YES axis (1.0 or 0.0).
    Used so realized_edge can be computed in a side-agnostic way."""
    return 1.0 if side == "YES" else 0.0


def _was_correct(predicted_p: float, market_p_at_pred: float, winning_side: str) -> bool:
    """True if the prediction was directionally right.

    If predicted_p > market_p, we'd have backed YES — correct iff YES won.
    If predicted_p < market_p, we'd have backed NO — correct iff NO won.
    If equal (no edge), call it neutral (not correct).
    """
    if predicted_p == market_p_at_pred:
        return False
    backed = "YES" if predicted_p > market_p_at_pred else "NO"
    return backed == winning_side


def _hours_between(later: datetime, earlier: datetime) -> float:
    if later is None or earlier is None:
        return 0.0
    return max(0.0, (later - earlier).total_seconds() / 3600.0)


def resolve_prediction(db: Session, pred: Prediction, *, final_yes_price: float,
                       resolved_at: Optional[datetime] = None,
                       resolution_source: str = "market_price_proxy") -> Optional[PredictionResult]:
    """Create-or-skip a PredictionResult for `pred`. Returns the row (existing
    or new). Dedup via UniqueConstraint on prediction_id."""
    existing = db.scalar(
        select(PredictionResult).where(PredictionResult.prediction_id == pred.id)
    )
    if existing is not None:
        return existing

    market = db.get(Market, pred.market_id)
    if market is None:
        return None

    resolved_at = resolved_at or local_now()
    winning = _winning_side(final_yes_price)
    market_p_at_pred = float(pred.initial_market_probability or market.yes_price or 0.0)
    predicted_p = float(pred.estimated_probability)
    actual_yes = _outcome_value(winning)
    realized_edge = actual_yes - predicted_p
    delay_hours = _hours_between(resolved_at, pred.created_at)

    result = PredictionResult(
        prediction_id=pred.id,
        market_id=pred.market_id,
        resolved_outcome=winning,
        was_correct=_was_correct(predicted_p, market_p_at_pred, winning),
        predicted_probability=predicted_p,
        market_probability_at_prediction=market_p_at_pred,
        realized_edge=realized_edge,
        category=pred.category or (market.category or "other"),
        resolution_source=resolution_source,
        resolution_delay_hours=delay_hours,
        resolved_at=resolved_at,
    )
    db.add(result)
    db.commit()
    db.refresh(result)
    log.info(
        "Resolved prediction %s: outcome=%s correct=%s edge=%.3f delay=%.1fh",
        pred.id, winning, result.was_correct, realized_edge, delay_hours,
    )

    _update_source_performance(db, pred, result)
    return result


def _update_source_performance(db: Session, pred: Prediction, result: PredictionResult) -> None:
    """Recompute aggregate stats for every source attached to the brief that
    produced this prediction. Rolled up per (source_id, category)."""
    if pred.brief_id is None:
        return
    mentions = list(
        db.scalars(
            select(SourceMention).where(SourceMention.research_brief_id == pred.brief_id)
        ).all()
    )
    if not mentions:
        return
    seen_sources = {m.source_id for m in mentions}

    for source_id in seen_sources:
        # Re-aggregate from scratch for this (source, category) — cheap and
        # avoids drift from per-event increments.
        related_predictions = list(
            db.execute(
                select(Prediction)
                .join(SourceMention, SourceMention.prediction_id == Prediction.id, isouter=True)
                .join(ResearchBrief, ResearchBrief.id == Prediction.brief_id)
                .where(
                    Prediction.category == result.category,
                    Prediction.id.in_(
                        select(SourceMention.prediction_id).where(
                            SourceMention.source_id == source_id,
                            SourceMention.prediction_id.is_not(None),
                        )
                    )
                    | Prediction.brief_id.in_(
                        select(SourceMention.research_brief_id).where(
                            SourceMention.source_id == source_id,
                        )
                    ),
                )
                .distinct()
            ).scalars().all()
        )

        results = list(
            db.scalars(
                select(PredictionResult).where(
                    PredictionResult.prediction_id.in_([p.id for p in related_predictions])
                )
            ).all()
        )

        total_mentions = int(
            db.scalar(
                select(func.count(SourceMention.id)).where(SourceMention.source_id == source_id)
            )
            or 0
        )
        n_resolved = len(results)
        n_correct = sum(1 for r in results if r.was_correct)
        avg_brier = (
            sum(
                (r.predicted_probability - _outcome_value(r.resolved_outcome)) ** 2
                for r in results
            ) / n_resolved
            if n_resolved
            else 0.0
        )
        avg_edge = (sum(r.realized_edge for r in results) / n_resolved) if n_resolved else 0.0
        profitability_proxy = avg_edge * n_correct  # crude — refine later

        row = db.scalar(
            select(SourcePerformance).where(
                SourcePerformance.source_id == source_id,
                SourcePerformance.category == result.category,
            )
        )
        if row is None:
            row = SourcePerformance(source_id=source_id, category=result.category)
            db.add(row)
        row.total_mentions = total_mentions
        row.linked_predictions = len(related_predictions)
        row.resolved_predictions = n_resolved
        row.correct_predictions = n_correct
        row.avg_brier = avg_brier
        row.avg_edge = avg_edge
        row.profitability_proxy = profitability_proxy
        row.updated_at = local_now()
        db.add(row)
    db.commit()


def resolve_expired_markets(db: Session) -> int:
    """Find predictions whose market has expired (or whose paper trade has
    closed) and don't yet have a PredictionResult. Returns count created."""
    now = local_now()
    candidates = list(
        db.scalars(
            select(Prediction)
            .join(Market, Market.id == Prediction.market_id)
            .where(
                Market.expires_at.is_not(None),
                Market.expires_at <= now,
                ~Prediction.id.in_(select(PredictionResult.prediction_id)),
            )
        ).all()
    )
    n = 0
    for p in candidates:
        market = db.get(Market, p.market_id)
        if market is None:
            continue
        if resolve_prediction(db, p, final_yes_price=float(market.yes_price)) is not None:
            n += 1
    if n:
        log.info("Resolved %d expired prediction(s)", n)
    return n


def resolve_closed_trades(db: Session) -> int:
    """For each PaperTrade that's CLOSED, ensure its prediction has a result.
    Returns count of new results created."""
    closed = list(
        db.scalars(
            select(PaperTrade).where(
                PaperTrade.status == "CLOSED",
                PaperTrade.prediction_id.is_not(None),
            )
        ).all()
    )
    n = 0
    for t in closed:
        pred = db.get(Prediction, t.prediction_id) if t.prediction_id else None
        if pred is None:
            continue
        existing = db.scalar(
            select(PredictionResult).where(PredictionResult.prediction_id == pred.id)
        )
        if existing is not None:
            continue
        market = db.get(Market, pred.market_id)
        final_price = float(t.exit_price if t.exit_price is not None else (market.yes_price if market else 0.5))
        if resolve_prediction(
            db, pred, final_yes_price=final_price, resolved_at=t.closed_at or local_now()
        ) is not None:
            n += 1
    if n:
        log.info("Resolved %d closed-trade prediction(s)", n)
    return n
