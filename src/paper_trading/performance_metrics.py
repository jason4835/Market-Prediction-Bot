from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from typing import Iterable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.models import PaperAccount, PaperTrade, PerformanceSnapshot
from src.utils.time import local_now


def _closed_trades(db: Session) -> list[PaperTrade]:
    return list(
        db.scalars(select(PaperTrade).where(PaperTrade.status == "CLOSED").order_by(PaperTrade.closed_at)).all()
    )


def win_rate(trades: Iterable[PaperTrade]) -> float:
    trades = list(trades)
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t.realized_pnl > 0)
    return wins / len(trades)


def brier_score(trades: Iterable[PaperTrade]) -> float:
    """Brier on the estimated probability vs. realized outcome.

    Outcome is YES=1 if realized_pnl > 0 and side == YES (or pnl < 0 and side == NO);
    we approximate true outcome from trade side + sign of pnl.
    """
    trades = [t for t in trades if t.status == "CLOSED"]
    if not trades:
        return 0.0
    total = 0.0
    for t in trades:
        won = t.realized_pnl > 0
        actual_yes = 1.0 if (won and t.side == "YES") or ((not won) and t.side == "NO") else 0.0
        total += (t.estimated_probability - actual_yes) ** 2
    return total / len(trades)


def profit_factor(trades: Iterable[PaperTrade]) -> float:
    gains = sum(t.realized_pnl for t in trades if t.realized_pnl > 0)
    losses = -sum(t.realized_pnl for t in trades if t.realized_pnl < 0)
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def max_drawdown(equity_curve: list[float]) -> float:
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    dd = 0.0
    for v in equity_curve:
        if v > peak:
            peak = v
        if peak > 0:
            dd = max(dd, (peak - v) / peak)
    return dd


def sharpe_ratio(returns: list[float]) -> float:
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    sd = math.sqrt(var)
    if sd == 0:
        return 0.0
    return mean / sd


def calibration_bins(trades: Iterable[PaperTrade], bins: int = 10) -> list[dict]:
    buckets: dict[int, list[PaperTrade]] = defaultdict(list)
    for t in trades:
        if t.status != "CLOSED":
            continue
        p = max(0.0, min(0.999999, t.estimated_probability))
        idx = int(p * bins)
        buckets[idx].append(t)
    out = []
    for i in range(bins):
        bucket = buckets.get(i, [])
        if not bucket:
            out.append({"bin": i, "predicted": (i + 0.5) / bins, "actual": None, "n": 0})
            continue
        predicted = sum(t.estimated_probability for t in bucket) / len(bucket)
        actual = sum(
            1.0
            for t in bucket
            if (t.realized_pnl > 0 and t.side == "YES") or (t.realized_pnl <= 0 and t.side == "NO")
        ) / len(bucket)
        out.append({"bin": i, "predicted": predicted, "actual": actual, "n": len(bucket)})
    return out


def cumulative_pnl_series(db: Session) -> list[dict]:
    """Live equity curve: starting_balance subtracted from snapshot balances, plus a
    final 'now' point reflecting current realized + unrealized P/L. Returns one
    point per PerformanceSnapshot (taken every full cycle) so the chart evolves
    even before any trade closes.
    """
    account = db.scalar(select(PaperAccount).limit(1))
    if account is None:
        return []

    start = float(account.starting_balance)
    snaps = list(
        db.scalars(select(PerformanceSnapshot).order_by(PerformanceSnapshot.taken_at)).all()
    )
    out: list[dict] = []
    for s in snaps:
        out.append({"t": s.taken_at.isoformat() if s.taken_at else "", "pnl": float(s.balance) - start})

    # Anchor a "now" point so the line extends to the current moment with live
    # unrealized P/L mixed in.
    now_pnl = float(account.realized_pnl) + float(account.unrealized_pnl)
    now_iso = (account.last_updated or local_now()).isoformat()
    if not out or abs(out[-1]["pnl"] - now_pnl) > 1e-6:
        out.append({"t": now_iso, "pnl": now_pnl})
    return out


def snapshot_performance(db: Session) -> PerformanceSnapshot:
    trades = _closed_trades(db)
    equity = [0.0]
    running = 0.0
    for t in trades:
        running += float(t.realized_pnl)
        equity.append(running)

    open_count = int(db.scalar(select(func.count(PaperTrade.id)).where(PaperTrade.status == "OPEN")) or 0)
    open_exposure = float(
        db.scalar(select(func.coalesce(func.sum(PaperTrade.size), 0.0)).where(PaperTrade.status == "OPEN")) or 0.0
    )
    account = db.scalar(select(PaperAccount).limit(1))
    balance = account.current_balance if account else 0.0

    snap = PerformanceSnapshot(
        balance=balance,
        win_rate=win_rate(trades),
        brier_score=brier_score(trades),
        max_drawdown=max_drawdown(equity),
        profit_factor=profit_factor(trades) if profit_factor(trades) != float("inf") else 0.0,
        sharpe=sharpe_ratio([float(t.realized_pnl) for t in trades]),
        open_positions=open_count,
        total_exposure=open_exposure,
        taken_at=local_now(),
    )
    db.add(snap)
    db.commit()
    return snap
