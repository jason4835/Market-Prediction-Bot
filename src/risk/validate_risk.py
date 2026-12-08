from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.models import (
    BotSettings,
    Market,
    PaperAccount,
    PaperTrade,
    Prediction,
    PredictionResult,
)
from src.prediction.edge_calculator import (
    net_edge_for_side,
    pick_side,
    signed_edge_for_side,
)
from src.risk.kelly import fractional_kelly
from src.utils.time import local_now

STOP_FILE = Path("STOP")


@dataclass
class RiskDecision:
    approved: bool
    side: str
    size: float
    edge: float
    market_price: float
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
    eff = float(getattr(prediction, "effective_probability", 0.0) or 0.0)
    return eff if eff > 0.0 else float(prediction.estimated_probability)


def _category_is_skipped(db: Session, settings: BotSettings, category: str) -> tuple[bool, str]:
    min_n = int(settings.category_skip_min_resolved)
    rows = list(
        db.scalars(select(PredictionResult).where(PredictionResult.category == category)).all()
    )
    if len(rows) < min_n:
        return (False, "")
    brier = sum(
        (r.predicted_probability - (1.0 if r.resolved_outcome == "YES" else 0.0)) ** 2 for r in rows
    ) / len(rows)
    if brier > 0.25:
        return (
            True,
            f"Category '{category}' shows negative skill (Brier {brier:.3f} over {len(rows)} resolved)",
        )
    return (False, "")


def validate_and_size(db: Session, prediction: Prediction, market: Market) -> RiskDecision:
    settings = _get_settings_row(db)
    account = _get_account(db)
    p_used = _effective_prob(prediction)
    side = pick_side(p_used, market.yes_price)
    price = market.yes_price if side == "YES" else market.no_price
    edge = net_edge_for_side(p_used, market.yes_price, market.no_price, side)
    if kill_switch_active():
        return RiskDecision(False, side, 0.0, edge, price, "Kill switch active (STOP file present)")
    if settings.bot_paused:
        return RiskDecision(False, side, 0.0, edge, price, "Bot is paused")
    skip, reason = _category_is_skipped(db, settings, prediction.category or "other")
    if skip:
        return RiskDecision(False, side, 0.0, edge, price, reason)
    opposite_side = db.scalar(
        select(PaperTrade.id).where(
            PaperTrade.market_id == market.id,
            PaperTrade.status == "OPEN",
            PaperTrade.side != side,
        )
    )
    if opposite_side is not None:
        return RiskDecision(
            False,
            side,
            0.0,
            edge,
            price,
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
                False,
                side,
                0.0,
                edge,
                price,
                "Scale-in disabled; same-side position already open",
            )
        if len(same_side) >= int(settings.max_positions_per_market):
            return RiskDecision(
                False,
                side,
                0.0,
                edge,
                price,
                f"Already at max_positions_per_market ({settings.max_positions_per_market})",
            )
        raw_new = signed_edge_for_side(p_used, market.yes_price, side)
        existing_edges = []
        for t in same_side:
            if t.side == "YES":
                existing_edges.append(float(t.estimated_probability) - float(t.entry_price))
            else:
                existing_edges.append(
                    1.0 - float(t.estimated_probability) - (1.0 - float(t.entry_price))
                )
        best_existing = max(existing_edges) if existing_edges else 0.0
        min_improvement = float(settings.scale_in_min_edge_improvement)
        if raw_new < best_existing + min_improvement:
            return RiskDecision(
                False,
                side,
                0.0,
                edge,
                price,
                f"Scale-in needs {min_improvement:.3f} edge improvement over best existing ({best_existing:.3f}); current raw edge {raw_new:.3f}",
            )
    if edge < settings.min_edge:
        return RiskDecision(
            False,
            side,
            0.0,
            edge,
            price,
            f"Net edge {edge:.3f} below min {settings.min_edge:.3f}",
        )
    if prediction.confidence < settings.min_confidence:
        return RiskDecision(
            False,
            side,
            0.0,
            edge,
            price,
            f"Confidence {prediction.confidence:.2f} below min {settings.min_confidence:.2f}",
        )
    p_for_side = p_used if side == "YES" else 1.0 - p_used
    trust = float(getattr(prediction, "trust_weight", 0.0) or 0.0)
    max_trust = float(settings.max_trust_weight) or 1.0
    trust_scale = max(0.3, min(1.0, trust / max_trust)) if max_trust > 0 else 0.3
    kelly_frac = float(settings.base_kelly_fraction) * trust_scale
    kelly_fraction = fractional_kelly(p_for_side, price, kelly_frac)
    raw_size = kelly_fraction * account.current_balance
    cap_size = settings.max_position_pct * account.current_balance
    size = min(raw_size, cap_size)
    if size <= 0.0:
        return RiskDecision(False, side, 0.0, edge, price, "Computed position size is zero")
    open_exposure = float(
        db.scalar(
            select(func.coalesce(func.sum(PaperTrade.size), 0.0)).where(PaperTrade.status == "OPEN")
        )
        or 0.0
    )
    max_total = settings.max_total_exposure_pct * account.current_balance
    if open_exposure + size > max_total:
        return RiskDecision(
            False,
            side,
            0.0,
            edge,
            price,
            f"Total exposure {open_exposure + size:.0f} would exceed cap {max_total:.0f}",
        )
    open_count = int(
        db.scalar(select(func.count(PaperTrade.id)).where(PaperTrade.status == "OPEN")) or 0
    )
    if open_count >= settings.max_concurrent_positions:
        return RiskDecision(
            False,
            side,
            0.0,
            edge,
            price,
            f"Already at max concurrent positions ({open_count})",
        )
    today_pnl = _today_realized_pnl(db)
    daily_limit = -abs(settings.daily_loss_limit_pct * account.starting_balance)
    if today_pnl <= daily_limit:
        return RiskDecision(
            False,
            side,
            0.0,
            edge,
            price,
            f"Daily loss limit reached ({today_pnl:.2f} <= {daily_limit:.2f})",
        )
    if account.peak_balance > 0:
        dd = (account.peak_balance - account.current_balance) / account.peak_balance
        if dd >= settings.max_drawdown_pct:
            return RiskDecision(
                False,
                side,
                0.0,
                edge,
                price,
                f"Max drawdown reached ({dd:.2%} >= {settings.max_drawdown_pct:.2%})",
            )
    return RiskDecision(True, side, size, edge, price, "approved")
