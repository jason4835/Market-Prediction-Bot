from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.models import BotSettings, Market, PaperAccount, PaperTrade, Prediction
from src.prediction.edge_calculator import pick_side, signed_edge_for_side
from src.risk.kelly import quarter_kelly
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


def validate_and_size(
    db: Session, prediction: Prediction, market: Market
) -> RiskDecision:
    settings = _get_settings_row(db)
    account = _get_account(db)

    side = pick_side(prediction.estimated_probability, market.yes_price)
    price = market.yes_price if side == "YES" else market.no_price
    edge = signed_edge_for_side(prediction.estimated_probability, market.yes_price, side)

    # 1. Kill switch
    if kill_switch_active():
        return RiskDecision(False, side, 0.0, edge, price, "Kill switch active (STOP file present)")

    # 2. Bot paused
    if settings.bot_paused:
        return RiskDecision(False, side, 0.0, edge, price, "Bot is paused")

    # 3. No duplicate positions on the same market (any side). Prevents
    # stacking the same bet across cycles or hedging the other side.
    existing = db.scalar(
        select(PaperTrade.id).where(
            PaperTrade.market_id == market.id,
            PaperTrade.status == "OPEN",
        )
    )
    if existing is not None:
        return RiskDecision(
            False, side, 0.0, edge, price,
            f"Already have an open position on this market (trade #{existing})",
        )

    # 4. Edge / confidence thresholds
    if edge < settings.min_edge:
        return RiskDecision(False, side, 0.0, edge, price, f"Edge {edge:.3f} below min {settings.min_edge:.3f}")
    if prediction.confidence < settings.min_confidence:
        return RiskDecision(
            False, side, 0.0, edge, price,
            f"Confidence {prediction.confidence:.2f} below min {settings.min_confidence:.2f}",
        )

    # 4. Quarter-Kelly, clamped to max position pct
    p_for_side = prediction.estimated_probability if side == "YES" else (1.0 - prediction.estimated_probability)
    kelly_fraction = quarter_kelly(p_for_side, price)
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
