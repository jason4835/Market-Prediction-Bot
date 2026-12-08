from __future__ import annotations

import threading

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.models import Market, PaperAccount, PaperTrade, Prediction
from src.risk.validate_risk import RiskDecision
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)
_ACCOUNT_LOCK = threading.Lock()


def _contracts(size_dollars: float, entry_price: float) -> float:
    if entry_price <= 0:
        return 0.0
    return size_dollars / entry_price


def _pnl_per_unit(side: str, entry_price: float, current_price: float) -> float:
    if entry_price <= 0:
        return 0.0
    return (current_price - entry_price) / entry_price


def open_trade(
    db: Session, market: Market, prediction: Prediction, decision: RiskDecision
) -> PaperTrade:
    trade = PaperTrade(
        market_id=market.id,
        prediction_id=prediction.id,
        side=decision.side,
        entry_price=decision.market_price,
        current_price=decision.market_price,
        estimated_probability=prediction.estimated_probability,
        market_probability=market.yes_price,
        edge=decision.edge,
        confidence=prediction.confidence,
        size=decision.size,
        unrealized_pnl=0.0,
        realized_pnl=0.0,
        status="OPEN",
        category=getattr(prediction, "category", None) or (market.category or "other"),
    )
    db.add(trade)
    db.commit()
    db.refresh(trade)
    log.info(
        "Opened paper trade #%d %s on market %d @ %.3f size=%.2f edge=%.3f",
        trade.id,
        trade.side,
        market.id,
        trade.entry_price,
        trade.size,
        trade.edge,
    )
    return trade


def close_trade(db: Session, trade_id: int, exit_price: float) -> PaperTrade | None:
    trade = db.get(PaperTrade, trade_id)
    if trade is None or trade.status != "OPEN":
        return trade
    trade.exit_price = exit_price
    trade.current_price = exit_price
    pnl_per_unit = _pnl_per_unit(trade.side, trade.entry_price, exit_price)
    trade.realized_pnl = pnl_per_unit * trade.size
    trade.unrealized_pnl = 0.0
    trade.status = "CLOSED"
    trade.closed_at = local_now()
    db.add(trade)
    db.commit()
    return trade


def recompute_all_realized_pnl(db: Session) -> dict:
    closed = list(db.scalars(select(PaperTrade).where(PaperTrade.status == "CLOSED")).all())
    old_total = sum(float(t.realized_pnl or 0.0) for t in closed)
    fixed = 0
    for t in closed:
        if t.exit_price is None or t.entry_price is None:
            continue
        correct = _pnl_per_unit(t.side, float(t.entry_price), float(t.exit_price)) * float(t.size)
        if abs(correct - float(t.realized_pnl or 0.0)) > 1e-06:
            t.realized_pnl = correct
            db.add(t)
            fixed += 1
    db.commit()
    new_total = sum(float(t.realized_pnl or 0.0) for t in closed)
    log.info(
        "Realized P/L backfill: %d / %d trades corrected, net delta = $%.2f",
        fixed,
        len(closed),
        new_total - old_total,
    )
    return {
        "fixed": fixed,
        "total": len(closed),
        "delta_realized": new_total - old_total,
    }


def settle_resolved_markets(db: Session) -> int:
    from src.scanners.polymarket_scanner import fetch_resolution_status

    open_trades = list(db.scalars(select(PaperTrade).where(PaperTrade.status == "OPEN")).all())
    if not open_trades:
        return 0
    by_market: dict[int, list[PaperTrade]] = {}
    for t in open_trades:
        by_market.setdefault(t.market_id, []).append(t)
    closed_count = 0
    for market_id, trades in by_market.items():
        market = db.get(Market, market_id)
        if market is None or market.source != "polymarket":
            continue
        is_closed, final_yes = fetch_resolution_status(market.external_id)
        if not is_closed or final_yes is None:
            continue
        log.info(
            "Polymarket reports market %d (%s) closed; final YES=%.3f. Settling %d open trade(s).",
            market.id,
            market.external_id,
            final_yes,
            len(trades),
        )
        market.yes_price = float(final_yes)
        market.no_price = max(0.0, 1.0 - float(final_yes))
        db.add(market)
        for t in trades:
            exit_price = float(market.yes_price if t.side == "YES" else market.no_price)
            close_trade(db, t.id, exit_price)
            closed_count += 1
    return closed_count


def settle_expired(db: Session) -> int:
    now = local_now()
    open_trades = db.scalars(select(PaperTrade).where(PaperTrade.status == "OPEN")).all()
    closed = 0
    for t in open_trades:
        market = db.get(Market, t.market_id)
        if market and market.expires_at and (market.expires_at <= now):
            exit_price = float(market.yes_price if t.side == "YES" else market.no_price)
            close_trade(db, t.id, exit_price)
            closed += 1
    return closed


def mark_to_market(db: Session) -> None:
    with _ACCOUNT_LOCK:
        open_trades = db.scalars(select(PaperTrade).where(PaperTrade.status == "OPEN")).all()
        total_unrealized = 0.0
        for t in open_trades:
            market = db.get(Market, t.market_id)
            if market is None:
                continue
            t.current_price = market.yes_price if t.side == "YES" else market.no_price
            pnl_per_unit = _pnl_per_unit(
                t.side,
                t.entry_price,
                market.yes_price if t.side == "YES" else market.no_price,
            )
            t.unrealized_pnl = pnl_per_unit * t.size
            total_unrealized += t.unrealized_pnl
            db.add(t)
        total_realized = float(
            db.scalar(select(func.coalesce(func.sum(PaperTrade.realized_pnl), 0.0))) or 0.0
        )
        account = db.scalar(select(PaperAccount).limit(1))
        if account is None:
            return
        account.realized_pnl = total_realized
        account.unrealized_pnl = total_unrealized
        account.current_balance = account.starting_balance + total_realized + total_unrealized
        today_iso = local_now().strftime("%Y-%m-%d")
        if account.daily_baseline_date != today_iso:
            account.daily_baseline_date = today_iso
            account.daily_baseline_balance = account.current_balance
        account.daily_pnl = account.current_balance - account.daily_baseline_balance
        account.peak_balance = max(account.peak_balance, account.current_balance)
        if account.peak_balance > 0:
            dd = (account.peak_balance - account.current_balance) / account.peak_balance
            account.max_drawdown = max(account.max_drawdown, dd)
        account.last_updated = local_now()
        db.add(account)
        db.commit()
