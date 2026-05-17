"""Prediction drift tracker.

For each prediction we capture the market's YES probability at well-known
checkpoints (1h, 4h, 12h, 24h, and resolution) so we can later answer
"did the market move toward what Claude predicted?".

Drift convention:
  drift_absolute = |current - initial|
  drift_signed   = current - initial         (for YES predictions)
                 = initial - current         (for NO predictions)

So a positive drift_signed always means the market moved in the direction
the prediction implied.

One row per (prediction, checkpoint_label) — guarded by a UniqueConstraint
in the model.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable, Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.models import Market, Prediction, PredictionDrift, PredictionResult
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)

# (label, minimum hours since prediction). Order matters — we walk newest
# checkpoint first when picking which to fill.
CHECKPOINTS: list[tuple[str, float]] = [
    ("24h", 24.0),
    ("12h", 12.0),
    ("4h", 4.0),
    ("1h", 1.0),
]
RESOLUTION_LABEL = "resolution"


def _side_for(pred: Prediction, market: Market) -> str:
    """Infer which side the prediction was on. We don't store side directly
    on Prediction, so derive: predicted_p > market_p_at_pred → YES, else NO.
    """
    initial = float(pred.initial_market_probability or market.yes_price or 0.0)
    return "YES" if float(pred.estimated_probability) >= initial else "NO"


def _signed_drift(side: str, initial: float, current: float) -> float:
    if side == "YES":
        return current - initial
    return initial - current


def _checkpoint_for_age(hours: float) -> Optional[str]:
    """Pick the most recent checkpoint this prediction has crossed."""
    for label, threshold in CHECKPOINTS:
        if hours >= threshold:
            return label
    return None


def _existing_labels(db: Session, prediction_id: int) -> set[str]:
    rows = db.scalars(
        select(PredictionDrift.checkpoint_label).where(PredictionDrift.prediction_id == prediction_id)
    ).all()
    return {str(r) for r in rows}


def _insert_drift(
    db: Session,
    pred: Prediction,
    market: Market,
    label: str,
    *,
    captured_at: Optional[datetime] = None,
) -> Optional[PredictionDrift]:
    captured_at = captured_at or local_now()
    initial = float(pred.initial_market_probability or market.yes_price or 0.0)
    current = float(market.yes_price or 0.0)
    side = _side_for(pred, market)
    hours = max(0.0, (captured_at - pred.created_at).total_seconds() / 3600.0) if pred.created_at else 0.0
    row = PredictionDrift(
        prediction_id=pred.id,
        market_id=pred.market_id,
        initial_market_probability=initial,
        current_market_probability=current,
        drift_absolute=abs(current - initial),
        drift_signed=_signed_drift(side, initial, current),
        hours_since_prediction=hours,
        checkpoint_label=label,
        captured_at=captured_at,
    )
    db.add(row)
    try:
        db.commit()
        return row
    except IntegrityError:
        db.rollback()
        return None


def capture_due_checkpoints(db: Session) -> int:
    """Walk unresolved predictions and create any drift rows for checkpoints
    they've crossed but don't yet have. Returns total rows created."""
    resolved_ids = set(
        db.scalars(select(PredictionResult.prediction_id)).all()
    )
    candidates = list(
        db.scalars(
            select(Prediction).where(
                ~Prediction.id.in_(select(PredictionResult.prediction_id))
            )
        ).all()
    )
    created = 0
    now = local_now()
    for pred in candidates:
        if pred.id in resolved_ids:
            continue
        if not pred.created_at:
            continue
        age_hours = (now - pred.created_at).total_seconds() / 3600.0
        if age_hours < 1.0:
            continue
        market = db.get(Market, pred.market_id)
        if market is None:
            continue
        existing = _existing_labels(db, pred.id)
        # Fill every threshold the prediction has already crossed.
        for label, threshold in CHECKPOINTS:
            if age_hours >= threshold and label not in existing:
                if _insert_drift(db, pred, market, label, captured_at=now) is not None:
                    created += 1
    if created:
        log.info("Drift: captured %d checkpoint row(s)", created)
    return created


def capture_resolution_drift(db: Session, pred: Prediction, *, captured_at: Optional[datetime] = None) -> Optional[PredictionDrift]:
    market = db.get(Market, pred.market_id)
    if market is None:
        return None
    existing = _existing_labels(db, pred.id)
    if RESOLUTION_LABEL in existing:
        return None
    return _insert_drift(db, pred, market, RESOLUTION_LABEL, captured_at=captured_at)
