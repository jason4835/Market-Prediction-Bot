from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.models import BotSettings, Market, PaperAccount, PaperTrade, Prediction, PredictionResult
from src.prediction.edge_calculator import net_edge_for_side, pick_side, signed_edge_for_side
from src.risk.kelly import fractional_kelly
from src.utils.time import local_now

STOP_FILE = Path("STOP")


@dataclass
class RiskDecision:
    approved: bool
    side: str
    size: float
    edge: float
    market_price: float  # market YES price for the chosen side (i.e. price you'd pay)
    reason: str


def kill_switch_active() -> bool:
    return STOP_FILE.exists()


def _get_settings_row(db: Session) -> BotSettings:
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        row = BotSettings()
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _get_account(db: Session) -> PaperAccount:
    row = db.scalar(select(PaperAccount).limit(1))
    if row is None:
        raise RuntimeError("PaperAccount not initialized; run init_db() first.")
    return row


def _today_realized_pnl(db: Session) -> float:
    start = local_now().replace(hour=0, minute=0, second=0, microsecond=0)
    total = db.scalar(
        select(func.coalesce(func.sum(PaperTrade.realized_pnl), 0.0)).where(
            PaperTrade.closed_at.is_not(None), PaperTrade.closed_at >= start
        )
    )
    return float(total or 0.0)


def _effective_prob(prediction: Prediction) -> float:
    """The calibration-shrunk probability used for trading. Falls back to the
    raw estimate for predictions made before v2 (effective_probability == 0)."""
    eff = float(getattr(prediction, "effective_probability", 0.0) or 0.0)
    return eff if eff > 0.0 else float(prediction.estimated_probability)


def _category_is_skipped(db: Session, settings: BotSettings, category: str) -> tuple[bool, str]:
    """Auto-skip categories that have demonstrated NEGATIVE skill: enough
    resolved predictions AND realized Brier worse than a coin flip. This is the
    'stop trading what doesn't work' discipline — the system prunes its own
    dead branches instead of bleeding on them forever."""
    min_n = int(settings.category_skip_min_resolved)
    rows = list(
        db.scalars(select(PredictionResult).where(PredictionResult.category == category)).all()
    )
    if len(rows) < min_n:
        return False, ""
    brier = sum(
        (r.predicted_probability - (1.0 if r.resolved_outcome == "YES" else 0.0)) ** 2
        for r in rows
    ) / len(rows)
    if brier > 0.25:  # worse than always saying 50%
        return True, f"Category '{category}' shows negative skill (Brier {brier:.3f} over {len(rows)} resolved)"
    return False, ""


def validate_and_size(
    db: Session, prediction: Prediction, market: Market
) -> RiskDecision:
    settings = _get_settings_row(db)
    account = _get_account(db)

    # Trade on the calibration-shrunk probability, not Claude's raw number.
    p_used = _effective_prob(prediction)
    side = pick_side(p_used, market.yes_price)
    price = market.yes_price if side == "YES" else market.no_price
    # Net edge = edge after crossing the half-spread on entry.
    edge = net_edge_for_side(p_used, market.yes_price, market.no_price, side)

    # 1. Kill switch
    if kill_switch_active():
        return RiskDecision(False, side, 0.0, edge, price, "Kill switch active (STOP file present)")

    # 2. Bot paused
    if settings.bot_paused:
        return RiskDecision(False, side, 0.0, edge, price, "Bot is paused")

    # 2b. Demonstrated-negative-skill category skip
    skip, reason = _category_is_skipped(db, settings, prediction.category or "other")
    if skip:
        return RiskDecision(False, side, 0.0, edge, price, reason)

    # 3. Same-market position rules:
    #    a) Block opposite-side stacking on the same market (no accidental
    #       hedging-to-flat).
    #    b) Same-side stacking is allowed only when scale-in is enabled AND
    #       the new entry's edge meaningfully beats the best existing entry.
    #       Cap the count via max_positions_per_market.
    opposite_side = db.scalar(
        select(PaperTrade.id).where(
            PaperTrade.market_id == market.id,
            PaperTrade.status == "OPEN",
            PaperTrade.side != side,
        )
    )
    if opposite_side is not None:
        return RiskDecision(
            False, side, 0.0, edge, price,
            f"Open opposite-side position exists on this market (trade #{opposite_side})",
        )

    same_side = list(
        db.scalars(
            select(PaperTrade).where(
                PaperTrade.market_id == market.id,
                PaperTrade.status == "OPEN",
                PaperTrade.side == side,
            )
        ).all()
    )
    if same_side:
        if not getattr(settings, "allow_scale_in", True):
            return RiskDecision(
                False, side, 0.0, edge, price,
                "Scale-in disabled; same-side position already open",
            )
        if len(same_side) >= int(settings.max_positions_per_market):
            return RiskDecision(
                False, side, 0.0, edge, price,
                f"Already at max_positions_per_market ({settings.max_positions_per_market})",
            )
        # Compare raw (pre-cost) edges on both sides so the scale-in test is
        # apples-to-apples with stored trades. We're asking "is THIS entry
        # materially better than the best existing entry on this market?"
        raw_new = signed_edge_for_side(p_used, market.yes_price, side)
        existing_edges = []
        for t in same_side:
            if t.side == "YES":
                existing_edges.append(float(t.estimated_probability) - float(t.entry_price))
            else:
                existing_edges.append((1.0 - float(t.estimated_probability)) - (1.0 - float(t.entry_price)))
        best_existing = max(existing_edges) if existing_edges else 0.0
        min_improvement = float(settings.scale_in_min_edge_improvement)
        if raw_new < best_existing + min_improvement:
            return RiskDecision(
                False, side, 0.0, edge, price,
                f"Scale-in needs {min_improvement:.3f} edge improvement over best "
                f"existing ({best_existing:.3f}); current raw edge {raw_new:.3f}",
            )

    # 4. Net-edge / confidence thresholds. Net edge is post-cost; the confidence
    # floor is a light sanity rail (confidence's real job is now sizing via the
    # trust weight, not gating).
    if edge < settings.min_edge:
        return RiskDecision(False, side, 0.0, edge, price, f"Net edge {edge:.3f} below min {settings.min_edge:.3f}")
    if prediction.confidence < settings.min_confidence:
        return RiskDecision(
            False, side, 0.0, edge, price,
            f"Confidence {prediction.confidence:.2f} below min {settings.min_confidence:.2f}",
        )

    # 4b. Trust-scaled fractional Kelly, clamped to max position pct.
    # Sizing uses the shrunk probability and scales the Kelly fraction by how
    # much trust the category has earned — unproven signals bet tiny, proven
    # ones bet up to the base fraction. This is the discipline that lets the
    # system grow into edge instead of front-loading risk on an unproven thesis.
    p_for_side = p_used if side == "YES" else (1.0 - p_used)
    trust = float(getattr(prediction, "trust_weight", 0.0) or 0.0)
    max_trust = float(settings.max_trust_weight) or 1.0
    # Scale base fraction by trust, with a floor so even fresh signals can take
    # a small position (30% of base) once they clear the net-edge gate.
    trust_scale = max(0.3, min(1.0, trust / max_trust)) if max_trust > 0 else 0.3
    kelly_frac = float(settings.base_kelly_fraction) * trust_scale
    kelly_fraction = fractional_kelly(p_for_side, price, kelly_frac)
    raw_size = kelly_fraction * account.current_balance
    cap_size = settings.max_position_pct * account.current_balance
    size = min(raw_size, cap_size)
    if size <= 0.0:
        return RiskDecision(False, side, 0.0, edge, price, "Computed position size is zero")

    # 5. Total exposure cap (sum of open trade sizes)
    open_exposure = float(
        db.scalar(
            select(func.coalesce(func.sum(PaperTrade.size), 0.0)).where(PaperTrade.status == "OPEN")
        )
        or 0.0
    )
    max_total = settings.max_total_exposure_pct * account.current_balance
    if open_exposure + size > max_total:
        return RiskDecision(
            False, side, 0.0, edge, price,
            f"Total exposure {open_exposure + size:.0f} would exceed cap {max_total:.0f}",
        )

    # 6. Max concurrent positions
    open_count = int(
        db.scalar(select(func.count(PaperTrade.id)).where(PaperTrade.status == "OPEN")) or 0
    )
    if open_count >= settings.max_concurrent_positions:
        return RiskDecision(
            False, side, 0.0, edge, price,
            f"Already at max concurrent positions ({open_count})",
        )

    # 7. Daily loss limit
    today_pnl = _today_realized_pnl(db)
    daily_limit = -abs(settings.daily_loss_limit_pct * account.starting_balance)
    if today_pnl <= daily_limit:
        return RiskDecision(
            False, side, 0.0, edge, price,
            f"Daily loss limit reached ({today_pnl:.2f} <= {daily_limit:.2f})",
        )

    # 8. Max drawdown
    if account.peak_balance > 0:
        dd = (account.peak_balance - account.current_balance) / account.peak_balance
        if dd >= settings.max_drawdown_pct:
            return RiskDecision(
                False, side, 0.0, edge, price,
                f"Max drawdown reached ({dd:.2%} >= {settings.max_drawdown_pct:.2%})",
            )

    return RiskDecision(True, side, size, edge, price, "approved")
