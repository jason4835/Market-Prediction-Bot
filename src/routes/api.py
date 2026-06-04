from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.auth import require_user_api
from src.database import get_session
from src.models import (
    BotSettings,
    LLMUsage,
    Market,
    MarketDivergence,
    PaperAccount,
    PaperTrade,
    Prediction,
    PredictionDrift,
    PredictionResult,
    ResearchBrief,
    ResearchSource,
    SourcePerformance,
    WatchlistSignal,
)
from src.paper_trading.performance_metrics import (
    brier_score,
    calibration_bins,
    cumulative_pnl_series,
    profit_factor,
    sharpe_ratio,
    win_rate,
)
from src.risk.validate_risk import STOP_FILE
from src.utils.time import local_now
from src.models import (
    BacktestResult,
    CryptoAccount,
    CryptoBacktestResult,
    CryptoCarryPosition,
    CryptoEquitySnapshot,
    CryptoFundingSnapshot,
    CryptoTrade,
    StockAccount,
    StockEquitySnapshot,
    StockPosition,
    StockSignal,
    StockTrade,
)
from src.scheduler import (
    status as scheduler_status,
    trigger_crypto_backtest,
    trigger_crypto_harvest,
    trigger_cycle,
    trigger_prediction,
    trigger_quant_backtest,
    trigger_quant_rebalance,
    trigger_research,
    trigger_scan,
)

router = APIRouter(prefix="/api", dependencies=[Depends(require_user_api)])


def _market_dict(m: Market) -> dict:
    return {
        "id": m.id,
        "source": m.source,
        "external_id": m.external_id,
        "question": m.question,
        "yes_price": m.yes_price,
        "no_price": m.no_price,
        "volume": m.volume,
        "liquidity": m.liquidity,
        "spread": m.spread,
        "opportunity_score": m.opportunity_score,
        "expires_at": m.expires_at.isoformat() if m.expires_at else None,
        "fetched_at": m.fetched_at.isoformat() if m.fetched_at else None,
    }


def _trade_dict(t: PaperTrade, market: Optional[Market]) -> dict:
    return {
        "id": t.id,
        "market_id": t.market_id,
        "market_title": market.question if market else "",
        "platform": market.source if market else "",
        "side": t.side,
        "entry_price": t.entry_price,
        "current_price": t.current_price,
        "exit_price": t.exit_price,
        "estimated_probability": t.estimated_probability,
        "market_probability": t.market_probability,
        "edge": t.edge,
        "confidence": t.confidence,
        "size": t.size,
        "unrealized_pnl": t.unrealized_pnl,
        "realized_pnl": t.realized_pnl,
        "status": t.status,
        "opened_at": t.opened_at.isoformat() if t.opened_at else None,
        "closed_at": t.closed_at.isoformat() if t.closed_at else None,
    }


@router.get("/status")
def api_status(db: Session = Depends(get_session)):
    settings_row = db.scalar(select(BotSettings).limit(1))
    base = scheduler_status()
    base["paused"] = bool(settings_row and settings_row.bot_paused)
    return base


@router.get("/account")
def api_account(db: Session = Depends(get_session)):
    acc = db.scalar(select(PaperAccount).limit(1))
    if acc is None:
        raise HTTPException(500, "Paper account not initialized")
    return {
        "starting_balance": acc.starting_balance,
        "current_balance": acc.current_balance,
        "realized_pnl": acc.realized_pnl,
        "unrealized_pnl": acc.unrealized_pnl,
        "daily_pnl": acc.daily_pnl,
        "peak_balance": acc.peak_balance,
        "max_drawdown": acc.max_drawdown,
        "last_updated": acc.last_updated.isoformat() if acc.last_updated else None,
    }


@router.get("/positions")
def api_positions(status: Optional[str] = None, db: Session = Depends(get_session)):
    stmt = select(PaperTrade).order_by(desc(PaperTrade.opened_at))
    if status:
        stmt = stmt.where(PaperTrade.status == status.upper())
    trades = list(db.scalars(stmt.limit(200)).all())
    return [_trade_dict(t, db.get(Market, t.market_id)) for t in trades]


@router.get("/markets")
def api_markets(limit: int = 50, db: Session = Depends(get_session)):
    rows = list(
        db.scalars(select(Market).order_by(Market.opportunity_score.desc()).limit(limit)).all()
    )
    return [_market_dict(m) for m in rows]


def _dedupe_latest_per_market(rows):
    """Given rows ordered newest-first, keep only the first per market_id."""
    seen: set[int] = set()
    out = []
    for r in rows:
        if r.market_id in seen:
            continue
        seen.add(r.market_id)
        out.append(r)
    return out


@router.get("/predictions")
def api_predictions(
    limit: int = 50,
    all: bool = False,
    db: Session = Depends(get_session),
):
    # Fetch a larger window when deduping so we don't get a short page after filtering.
    fetch_n = limit if all else limit * 5
    rows = list(
        db.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(fetch_n)).all()
    )
    if not all:
        rows = _dedupe_latest_per_market(rows)[:limit]
    out = []
    for p in rows:
        market = db.get(Market, p.market_id)
        out.append(
            {
                "id": p.id,
                "market_id": p.market_id,
                "market_title": market.question if market else "",
                "platform": market.source if market else "",
                "estimated_probability": p.estimated_probability,
                "effective_probability": getattr(p, "effective_probability", 0.0),
                "trust_weight": getattr(p, "trust_weight", 0.0),
                "category": getattr(p, "category", "other"),
                "market_probability": market.yes_price if market else None,
                "confidence": p.confidence,
                "reasoning_summary": p.reasoning_summary,
                "bull_case": p.bull_case,
                "bear_case": p.bear_case,
                "uncertainties": json.loads(p.uncertainties_json or "[]"),
                "model": p.model,
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
        )
    return out


@router.get("/research")
def api_research(
    limit: int = 50,
    all: bool = False,
    db: Session = Depends(get_session),
):
    fetch_n = limit if all else limit * 5
    rows = list(
        db.scalars(select(ResearchBrief).order_by(ResearchBrief.created_at.desc()).limit(fetch_n)).all()
    )
    if not all:
        rows = _dedupe_latest_per_market(rows)[:limit]
    out = []
    for r in rows:
        market = db.get(Market, r.market_id)
        out.append(
            {
                "id": r.id,
                "market_id": r.market_id,
                "market_title": market.question if market else "",
                "summary": r.summary,
                "bull_narrative": r.bull_narrative,
                "bear_narrative": r.bear_narrative,
                "sources": json.loads(r.sources_json or "[]"),
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
        )
    return out


@router.get("/metrics")
def api_metrics(db: Session = Depends(get_session)):
    trades = list(db.scalars(select(PaperTrade).where(PaperTrade.status == "CLOSED")).all())
    pf = profit_factor(trades)
    return {
        "win_rate": win_rate(trades),
        "brier_score": brier_score(trades),
        "profit_factor": pf if pf != float("inf") else None,
        "sharpe": sharpe_ratio([float(t.realized_pnl) for t in trades]),
        "calibration": calibration_bins(trades),
        "cumulative_pnl": cumulative_pnl_series(db),
        "n_closed": len(trades),
    }


def _signal_dict(s: WatchlistSignal) -> dict:
    return {
        "id": s.id,
        "market_id": s.market_id,
        "market_title": s.market_title,
        "platform": s.platform,
        "side": s.side,
        "market_probability": s.market_probability,
        "estimated_probability": s.estimated_probability,
        "edge": s.edge,
        "confidence": s.confidence,
        "bullish_summary": s.bullish_summary,
        "bearish_summary": s.bearish_summary,
        "reasoning_summary": s.reasoning_summary,
        "skip_reason": s.skip_reason,
        "status": s.status,
        "promoted_to_trade": s.promoted_to_trade,
        "paper_trade_id": s.paper_trade_id,
        "created_at": s.created_at.isoformat() if s.created_at else None,
        "expires_at": s.expires_at.isoformat() if s.expires_at else None,
    }


def _dedupe_signals_per_market_side(rows):
    """Given signal rows, keep only one per (market_id, side) — the freshest."""
    rows_sorted = sorted(rows, key=lambda s: s.created_at or 0, reverse=True)
    seen: set[tuple[int, str]] = set()
    out = []
    for s in rows_sorted:
        key = (s.market_id, s.side)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _open_position_keys(db: Session) -> set[tuple[int, str]]:
    """Return {(market_id, side)} for currently held OPEN positions.

    Used to auto-hide ACTIVE watchlist signals that match an existing position.
    Opposite-side signals stay visible — they're real opportunities on the
    other half of a market we're already in.
    """
    rows = db.execute(
        select(PaperTrade.market_id, PaperTrade.side).where(PaperTrade.status == "OPEN")
    ).all()
    return {(int(mid), str(side)) for (mid, side) in rows}


@router.get("/watchlist")
def api_watchlist(
    limit: int = 200,
    all: bool = False,
    db: Session = Depends(get_session),
):
    fetch_n = limit if all else limit * 5
    rows = list(
        db.scalars(select(WatchlistSignal).order_by(desc(WatchlistSignal.created_at)).limit(fetch_n)).all()
    )
    if not all:
        # Hide ACTIVE signals that match a currently open (market, side); keep
        # PROMOTED/EXPIRED and any opposite-side signals visible.
        held = _open_position_keys(db)
        rows = [
            s for s in rows
            if not (s.status == "ACTIVE" and (s.market_id, s.side) in held)
        ]
        rows = _dedupe_signals_per_market_side(rows)[:limit]
    return [_signal_dict(s) for s in rows]


@router.get("/watchlist/active")
def api_watchlist_active(
    limit: int = 200,
    all: bool = False,
    db: Session = Depends(get_session),
):
    fetch_n = limit if all else limit * 5
    rows = list(
        db.scalars(
            select(WatchlistSignal)
            .where(WatchlistSignal.status == "ACTIVE")
            .order_by(desc(WatchlistSignal.edge))
            .limit(fetch_n)
        ).all()
    )
    if not all:
        held = _open_position_keys(db)
        rows = [s for s in rows if (s.market_id, s.side) not in held]
        # Dedupe by (market, side) then re-sort by edge desc
        rows = _dedupe_signals_per_market_side(rows)
        rows.sort(key=lambda s: s.edge, reverse=True)
        rows = rows[:limit]
    return [_signal_dict(s) for s in rows]


@router.get("/watchlist/expired")
def api_watchlist_expired(limit: int = 200, db: Session = Depends(get_session)):
    rows = list(
        db.scalars(
            select(WatchlistSignal)
            .where(WatchlistSignal.status == "EXPIRED")
            .order_by(desc(WatchlistSignal.expires_at))
            .limit(limit)
        ).all()
    )
    return [_signal_dict(s) for s in rows]


# ---------- v1.5 analytics ----------


def _outcome_value(side: str) -> float:
    return 1.0 if side == "YES" else 0.0


@router.get("/prediction-results")
def api_prediction_results(limit: int = 200, category: str | None = None, db: Session = Depends(get_session)):
    stmt = select(PredictionResult).order_by(desc(PredictionResult.resolved_at)).limit(limit)
    if category:
        stmt = stmt.where(PredictionResult.category == category)
    rows = list(db.scalars(stmt).all())
    out = []
    for r in rows:
        market = db.get(Market, r.market_id)
        out.append({
            "id": r.id,
            "prediction_id": r.prediction_id,
            "market_id": r.market_id,
            "market_title": market.question if market else "",
            "resolved_outcome": r.resolved_outcome,
            "was_correct": r.was_correct,
            "predicted_probability": r.predicted_probability,
            "market_probability_at_prediction": r.market_probability_at_prediction,
            "realized_edge": r.realized_edge,
            "category": r.category,
            "resolution_source": r.resolution_source,
            "resolution_delay_hours": r.resolution_delay_hours,
            "resolved_at": r.resolved_at.isoformat() if r.resolved_at else None,
        })
    return out


@router.get("/calibration/by-category")
def api_calibration_by_category(db: Session = Depends(get_session)):
    """Per-category accuracy + Brier + count over all resolved predictions."""
    rows = list(db.scalars(select(PredictionResult)).all())
    by_cat: dict[str, list[PredictionResult]] = {}
    for r in rows:
        by_cat.setdefault(r.category or "other", []).append(r)
    out = []
    overall_brier = 0.0
    overall_correct = 0
    for cat, items in sorted(by_cat.items()):
        n = len(items)
        correct = sum(1 for r in items if r.was_correct)
        brier = (
            sum((r.predicted_probability - _outcome_value(r.resolved_outcome)) ** 2 for r in items) / n
            if n else 0.0
        )
        overall_brier += brier * n
        overall_correct += correct
        out.append({
            "category": cat,
            "n": n,
            "accuracy": correct / n if n else 0.0,
            "brier": brier,
            "avg_realized_edge": (sum(r.realized_edge for r in items) / n) if n else 0.0,
        })
    total_n = sum(c["n"] for c in out)
    overall = {
        "n": total_n,
        "accuracy": overall_correct / total_n if total_n else 0.0,
        "brier": (overall_brier / total_n) if total_n else 0.0,
    }
    return {"by_category": out, "overall": overall}


@router.get("/sources/performance")
def api_sources_performance(limit: int = 200, sort: str = "accuracy", db: Session = Depends(get_session)):
    """List every research source ever used, joining performance rollups when
    available. Sources with no resolved predictions still appear with a
    mention count so the operator can see what feeds are pulling weight."""
    from src.models import SourceMention

    # All sources we've ever touched, with mention counts
    mention_counts = dict(
        db.execute(
            select(SourceMention.source_id, func.count(SourceMention.id))
            .group_by(SourceMention.source_id)
        ).all()
    )
    perf_by_source: dict[int, list[SourcePerformance]] = {}
    for sp in db.scalars(select(SourcePerformance)).all():
        perf_by_source.setdefault(sp.source_id, []).append(sp)

    sources = list(db.scalars(select(ResearchSource)).all())
    out = []
    for src in sources:
        perfs = perf_by_source.get(src.id, [])
        if perfs:
            # One row per (source, category) we have performance for
            for sp in perfs:
                accuracy = (sp.correct_predictions / sp.resolved_predictions) if sp.resolved_predictions else 0.0
                out.append({
                    "source_id": src.id,
                    "name": src.name,
                    "url": src.url,
                    "source_type": src.source_type,
                    "category": sp.category,
                    "total_mentions": int(mention_counts.get(src.id, sp.total_mentions or 0)),
                    "linked_predictions": sp.linked_predictions,
                    "resolved_predictions": sp.resolved_predictions,
                    "correct_predictions": sp.correct_predictions,
                    "accuracy": accuracy,
                    "avg_brier": sp.avg_brier,
                    "avg_edge": sp.avg_edge,
                    "profitability_proxy": sp.profitability_proxy,
                    "updated_at": sp.updated_at.isoformat() if sp.updated_at else None,
                })
        else:
            out.append({
                "source_id": src.id,
                "name": src.name,
                "url": src.url,
                "source_type": src.source_type,
                "category": src.category,
                "total_mentions": int(mention_counts.get(src.id, 0)),
                "linked_predictions": 0,
                "resolved_predictions": 0,
                "correct_predictions": 0,
                "accuracy": 0.0,
                "avg_brier": 0.0,
                "avg_edge": 0.0,
                "profitability_proxy": 0.0,
                "updated_at": None,
            })

    # Sorting: rows with resolved data rank by the chosen metric; rows with
    # zero resolved fall to the bottom (sorted by mention count desc).
    def sort_key(r):
        has_data = r["resolved_predictions"] > 0
        if not has_data:
            return (1, -r["total_mentions"])
        primary = {
            "accuracy": (-r["accuracy"], -r["resolved_predictions"]),
            "resolved": (-r["resolved_predictions"],),
            "brier":    (r["avg_brier"],),
            "edge":     (-r["avg_edge"],),
        }.get(sort, (-r["accuracy"], -r["resolved_predictions"]))
        return (0,) + tuple(primary)

    out.sort(key=sort_key)
    return out[:limit]


@router.get("/llm-usage")
def api_llm_usage(limit: int = 100, db: Session = Depends(get_session)):
    """Recent LLM calls + today / week / month cost cards + by operation/model.

    Defensive: every sub-query is wrapped so a missing column or table on a
    partially-migrated database returns zero for that section instead of 500-ing
    the whole endpoint. Any failure path is also surfaced in the response
    under `_warnings` so the operator can see what's broken.
    """
    from datetime import timedelta
    from src.utils.time import local_now

    now = local_now()
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week = today - timedelta(days=7)
    month = today - timedelta(days=30)
    warnings: list[str] = []

    def _safe(fn, default, label):
        try:
            return fn()
        except Exception as exc:
            msg = f"{label}: {type(exc).__name__}: {str(exc)[:160]}"
            warnings.append(msg)
            try:
                db.rollback()
            except Exception:
                pass
            return default

    def _spend(since):
        return float(db.scalar(
            select(func.coalesce(func.sum(LLMUsage.estimated_cost), 0.0)).where(LLMUsage.created_at >= since)
        ) or 0.0)

    def _tokens(since):
        return int(db.scalar(
            select(func.coalesce(func.sum(LLMUsage.total_tokens), 0)).where(LLMUsage.created_at >= since)
        ) or 0)

    def _calls(since, success=None):
        stmt = select(func.count(LLMUsage.id)).where(LLMUsage.created_at >= since)
        if success is not None:
            stmt = stmt.where(LLMUsage.success.is_(success))
        return int(db.scalar(stmt) or 0)

    cost_today  = _safe(lambda: _spend(today),  0.0, "cost_today")
    cost_week   = _safe(lambda: _spend(week),   0.0, "cost_week")
    cost_month  = _safe(lambda: _spend(month),  0.0, "cost_month")
    tokens_today = _safe(lambda: _tokens(today), 0, "tokens_today")
    calls_today = _safe(lambda: _calls(today),  0, "calls_today")
    failed_today = _safe(lambda: _calls(today, success=False), 0, "failed_today")

    def _by_op():
        return list(db.execute(
            select(LLMUsage.operation, func.count(LLMUsage.id), func.coalesce(func.sum(LLMUsage.estimated_cost), 0.0))
            .where(LLMUsage.created_at >= week)
            .group_by(LLMUsage.operation)
        ).all())
    by_op = _safe(_by_op, [], "by_operation")

    def _by_model():
        return list(db.execute(
            select(LLMUsage.model, func.count(LLMUsage.id), func.coalesce(func.sum(LLMUsage.estimated_cost), 0.0))
            .where(LLMUsage.created_at >= week)
            .group_by(LLMUsage.model)
        ).all())
    by_model = _safe(_by_model, [], "by_model")

    def _recent():
        return list(db.scalars(select(LLMUsage).order_by(desc(LLMUsage.created_at)).limit(limit)).all())
    recent = _safe(_recent, [], "recent")

    # Budget read separately — if the new BotSettings columns are missing
    # we still want the rest of the endpoint to work.
    def _budget():
        from sqlalchemy import text as _text
        row = db.execute(_text("SELECT daily_llm_budget FROM settings LIMIT 1")).fetchone()
        return float(row[0]) if row and row[0] is not None else 0.0
    budget = _safe(_budget, 0.0, "daily_budget")

    return {
        "cost_today": cost_today,
        "cost_week": cost_week,
        "cost_month": cost_month,
        "tokens_today": tokens_today,
        "calls_today": calls_today,
        "failed_calls_today": failed_today,
        "daily_budget": budget,
        "budget_used_pct": (cost_today / budget) if budget else 0.0,
        "by_operation": [{"operation": op or "other", "calls": c, "cost": float(cost)} for op, c, cost in by_op],
        "by_model": [{"model": m or "?", "calls": c, "cost": float(cost)} for m, c, cost in by_model],
        "recent": [{
            "id": u.id,
            "model": u.model,
            "operation": u.operation,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "total_tokens": u.total_tokens,
            "estimated_cost": u.estimated_cost,
            "success": u.success,
            "error_message": u.error_message,
            "created_at": u.created_at.isoformat() if u.created_at else None,
        } for u in recent],
        "_warnings": warnings,
    }


@router.get("/drift")
def api_drift(limit: int = 200, db: Session = Depends(get_session)):
    rows = list(db.scalars(select(PredictionDrift).order_by(desc(PredictionDrift.captured_at)).limit(limit)).all())
    out = []
    for d in rows:
        market = db.get(Market, d.market_id)
        out.append({
            "id": d.id,
            "prediction_id": d.prediction_id,
            "market_id": d.market_id,
            "market_title": market.question if market else "",
            "category": market.category if market else "other",
            "initial_market_probability": d.initial_market_probability,
            "current_market_probability": d.current_market_probability,
            "drift_absolute": d.drift_absolute,
            "drift_signed": d.drift_signed,
            "hours_since_prediction": d.hours_since_prediction,
            "checkpoint_label": d.checkpoint_label,
            "captured_at": d.captured_at.isoformat() if d.captured_at else None,
        })
    # Aggregates per checkpoint
    by_cp: dict[str, list[PredictionDrift]] = {}
    all_rows = list(db.scalars(select(PredictionDrift)).all())
    for d in all_rows:
        by_cp.setdefault(d.checkpoint_label, []).append(d)
    agg = []
    for label in ["1h", "4h", "12h", "24h", "resolution"]:
        items = by_cp.get(label, [])
        n = len(items)
        avg = (sum(d.drift_signed for d in items) / n) if n else 0.0
        pct_positive = (sum(1 for d in items if d.drift_signed > 0) / n) if n else 0.0
        agg.append({"checkpoint": label, "n": n, "avg_signed_drift": avg, "pct_positive": pct_positive})
    return {"recent": out, "by_checkpoint": agg}


@router.get("/drift/by-category")
def api_drift_by_category(db: Session = Depends(get_session)):
    rows = list(db.execute(
        select(Market.category, PredictionDrift.checkpoint_label, PredictionDrift.drift_signed)
        .join(Market, Market.id == PredictionDrift.market_id)
    ).all())
    by_pair: dict[tuple[str, str], list[float]] = {}
    for cat, label, ds in rows:
        by_pair.setdefault((cat or "other", label), []).append(float(ds))
    out = []
    for (cat, label), vals in by_pair.items():
        n = len(vals)
        out.append({
            "category": cat,
            "checkpoint": label,
            "n": n,
            "avg_signed_drift": (sum(vals) / n) if n else 0.0,
            "pct_positive": (sum(1 for v in vals if v > 0) / n) if n else 0.0,
        })
    out.sort(key=lambda r: (r["category"], r["checkpoint"]))
    return out


@router.get("/divergences")
def api_divergences(limit: int = 100, db: Session = Depends(get_session)):
    rows = list(
        db.scalars(select(MarketDivergence).order_by(desc(MarketDivergence.gap)).limit(limit)).all()
    )
    return [
        {
            "id": d.id,
            "source_a": d.source_a,
            "source_b": d.source_b,
            "question_a": d.question_a,
            "question_b": d.question_b,
            "yes_price_a": d.yes_price_a,
            "yes_price_b": d.yes_price_b,
            "gap": d.gap,
            "similarity": d.similarity,
            "cheaper_source": d.cheaper_source,
            "detected_at": d.detected_at.isoformat() if d.detected_at else None,
        }
        for d in rows
    ]


# ---------- crypto funding carry ----------


@router.get("/crypto/account")
def api_crypto_account(db: Session = Depends(get_session)):
    a = db.scalar(select(CryptoAccount).limit(1))
    if a is None:
        return {}
    return {
        "starting_balance": a.starting_balance, "cash": a.cash, "equity": a.equity,
        "realized_pnl": a.realized_pnl, "fees_paid": a.fees_paid,
        "peak_equity": a.peak_equity, "max_drawdown": a.max_drawdown,
        "total_return": (a.equity / a.starting_balance - 1.0) if a.starting_balance else 0.0,
        "paper_start_date": a.paper_start_date.isoformat() if a.paper_start_date else None,
        "last_rebalance_at": a.last_rebalance_at.isoformat() if a.last_rebalance_at else None,
        "last_run_at": a.last_run_at.isoformat() if a.last_run_at else None,
    }


@router.get("/crypto/funding")
def api_crypto_funding(db: Session = Depends(get_session)):
    rows = list(db.scalars(select(CryptoFundingSnapshot).order_by(desc(CryptoFundingSnapshot.funding_apr))).all())
    return [{
        "coin": r.coin, "inst_id": r.inst_id, "funding_rate": r.funding_rate,
        "funding_apr": r.funding_apr, "mark_price": r.mark_price,
        "next_funding_time": r.next_funding_time, "selected": r.selected,
    } for r in rows]


@router.get("/crypto/positions")
def api_crypto_positions(db: Session = Depends(get_session)):
    rows = list(db.scalars(select(CryptoCarryPosition).where(CryptoCarryPosition.status == "OPEN").order_by(desc(CryptoCarryPosition.notional))).all())
    return [{
        "coin": p.coin, "notional": p.notional, "entry_funding_apr": p.entry_funding_apr,
        "current_funding_apr": p.current_funding_apr, "accrued_funding": p.accrued_funding,
        "fees": p.fees, "opened_at": p.opened_at.isoformat() if p.opened_at else None,
    } for p in rows]


@router.get("/crypto/equity")
def api_crypto_equity(limit: int = 500, db: Session = Depends(get_session)):
    rows = list(db.scalars(select(CryptoEquitySnapshot).order_by(CryptoEquitySnapshot.taken_at).limit(limit)).all())
    return [{"t": s.taken_at.isoformat() if s.taken_at else "", "equity": s.equity} for s in rows]


@router.get("/crypto/trades")
def api_crypto_trades(limit: int = 100, db: Session = Depends(get_session)):
    rows = list(db.scalars(select(CryptoTrade).order_by(desc(CryptoTrade.created_at)).limit(limit)).all())
    return [{
        "coin": t.coin, "action": t.action, "notional": t.notional,
        "funding_apr": t.funding_apr, "fee": t.fee,
        "created_at": t.created_at.isoformat() if t.created_at else None,
    } for t in rows]


@router.get("/crypto/backtest")
def api_crypto_backtest(db: Session = Depends(get_session)):
    b = db.scalar(select(CryptoBacktestResult).order_by(desc(CryptoBacktestResult.created_at)).limit(1))
    if b is None:
        return {}
    return {
        "created_at": b.created_at.isoformat() if b.created_at else None,
        "n_periods": b.n_periods, "apr": b.apr, "vol": b.vol, "sharpe": b.sharpe,
        "max_drawdown": b.max_drawdown, "pct_periods_positive": b.pct_periods_positive,
        "curve": json.loads(b.curve_json or "[]"),
    }


@router.post("/crypto/harvest")
def api_crypto_harvest():
    trigger_crypto_harvest()
    return {"queued": True, "job": "crypto-harvest"}


@router.post("/crypto/backtest")
def api_crypto_run_backtest():
    trigger_crypto_backtest()
    return {"queued": True, "job": "crypto-backtest"}


# ---------- quant equities ----------


@router.get("/quant/account")
def api_quant_account(db: Session = Depends(get_session)):
    a = db.scalar(select(StockAccount).limit(1))
    if a is None:
        return {}
    ret_pct = (a.equity / a.starting_balance - 1.0) if a.starting_balance else 0.0
    leverage = (a.invested / a.equity) if a.equity else 0.0
    return {
        "starting_balance": a.starting_balance, "cash": a.cash, "equity": a.equity,
        "invested": a.invested, "realized_pnl": a.realized_pnl, "unrealized_pnl": a.unrealized_pnl,
        "peak_equity": a.peak_equity, "max_drawdown": a.max_drawdown, "total_return": ret_pct,
        "leverage": leverage,  # invested / equity (>1 = borrowing on margin, by design)
        "paper_start_date": a.paper_start_date.isoformat() if a.paper_start_date else None,
        "last_rebalance_at": a.last_rebalance_at.isoformat() if a.last_rebalance_at else None,
        "last_updated": a.last_updated.isoformat() if a.last_updated else None,
    }


@router.get("/quant/positions")
def api_quant_positions(db: Session = Depends(get_session)):
    rows = list(db.scalars(select(StockPosition).order_by(desc(StockPosition.market_value))).all())
    return [{
        "ticker": p.ticker, "shares": p.shares, "avg_price": p.avg_price, "current_price": p.current_price,
        "target_weight": p.target_weight, "market_value": p.market_value, "unrealized_pnl": p.unrealized_pnl,
        "updated_at": p.updated_at.isoformat() if p.updated_at else None,
    } for p in rows]


@router.get("/quant/signals")
def api_quant_signals(db: Session = Depends(get_session)):
    rows = list(db.scalars(select(StockSignal).order_by(desc(StockSignal.momentum_score))).all())
    return [{
        "ticker": s.ticker, "momentum_score": s.momentum_score, "vol_annual": s.vol_annual,
        "above_sma": s.above_sma, "abs_momentum": s.abs_momentum, "eligible": s.eligible,
        "selected": s.selected, "weight": s.weight,
        "rebalance_at": s.rebalance_at.isoformat() if s.rebalance_at else None,
    } for s in rows]


@router.get("/quant/equity")
def api_quant_equity(limit: int = 500, db: Session = Depends(get_session)):
    rows = list(db.scalars(select(StockEquitySnapshot).order_by(StockEquitySnapshot.taken_at).limit(limit)).all())
    out = [{"t": s.taken_at.isoformat() if s.taken_at else "", "equity": s.equity, "drawdown": s.drawdown} for s in rows]
    # Append a live "now" point so the curve's end matches the live equity card
    # (snapshots are daily; positions mark to market continuously).
    acc = db.scalar(select(StockAccount).limit(1))
    if acc is not None:
        now_iso = (acc.last_updated or local_now()).isoformat()
        if not out or out[-1]["equity"] != acc.equity:
            out.append({"t": now_iso, "equity": acc.equity, "drawdown": acc.max_drawdown})
    return out


@router.get("/quant/trades")
def api_quant_trades(limit: int = 100, db: Session = Depends(get_session)):
    rows = list(db.scalars(select(StockTrade).order_by(desc(StockTrade.created_at)).limit(limit)).all())
    return [{
        "ticker": t.ticker, "side": t.side, "shares": t.shares, "price": t.price,
        "value": t.value, "cost": t.cost, "reason": t.reason,
        "created_at": t.created_at.isoformat() if t.created_at else None,
    } for t in rows]


@router.get("/quant/backtest")
def api_quant_backtest(db: Session = Depends(get_session)):
    b = db.scalar(select(BacktestResult).order_by(desc(BacktestResult.created_at)).limit(1))
    if b is None:
        return {}
    return {
        "created_at": b.created_at.isoformat() if b.created_at else None,
        "config": json.loads(b.config_json or "{}"),
        "n_days": b.n_days, "avg_turnover": b.avg_turnover,
        "cagr": b.cagr, "vol": b.vol, "sharpe": b.sharpe, "sortino": b.sortino,
        "max_drawdown": b.max_drawdown, "calmar": b.calmar,
        "oos_cagr": b.oos_cagr, "oos_sharpe": b.oos_sharpe,
        "bench_cagr": b.bench_cagr, "bench_sharpe": b.bench_sharpe, "bench_max_drawdown": b.bench_max_drawdown,
        "curve": json.loads(b.curve_json or "[]"),
    }


@router.post("/quant/rebalance")
def api_quant_rebalance():
    trigger_quant_rebalance()
    return {"queued": True, "job": "quant-rebalance"}


@router.post("/quant/backtest")
def api_quant_run_backtest():
    trigger_quant_backtest()
    return {"queued": True, "job": "quant-backtest"}


# ---------- controls ----------


@router.post("/recompute-realized-pnl")
def post_recompute_realized_pnl(db: Session = Depends(get_session)):
    """One-shot: walk every CLOSED paper trade and rewrite its realized_pnl
    using the current (corrected) PnL formula. Old NO-side closes from before
    the May 17 inversion fix were left frozen with wrong values; this brings
    them in line. Mark-to-market runs after to refresh account aggregates.
    """
    from src.paper_trading.paper_trade_engine import mark_to_market, recompute_all_realized_pnl

    result = recompute_all_realized_pnl(db)
    mark_to_market(db)
    return result


@router.post("/close-duplicates")
def post_close_duplicates(db: Session = Depends(get_session)):
    """Clean up stacked positions and stacked watchlist signals from before
    the per-market guards existed. Keeps the oldest open trade per market and
    closes the rest at the current market price; keeps the newest active
    watchlist signal per (market, side) and expires the rest.
    """
    from collections import defaultdict

    from src.paper_trading.paper_trade_engine import close_trade, mark_to_market

    # Group open trades by market
    open_trades = list(
        db.scalars(select(PaperTrade).where(PaperTrade.status == "OPEN").order_by(PaperTrade.opened_at)).all()
    )
    by_market: dict[int, list[PaperTrade]] = defaultdict(list)
    for t in open_trades:
        by_market[t.market_id].append(t)

    closed = 0
    for market_id, trades in by_market.items():
        if len(trades) < 2:
            continue
        market = db.get(Market, market_id)
        if market is None:
            continue
        # Keep oldest (trades already sorted asc by opened_at); close the rest
        for dup in trades[1:]:
            exit_price = market.yes_price if dup.side == "YES" else market.no_price
            close_trade(db, dup.id, exit_price)
            closed += 1
    if closed:
        mark_to_market(db)

    # Watchlist signal dedup — newest ACTIVE per (market, side) wins
    active_signals = list(
        db.scalars(
            select(WatchlistSignal)
            .where(WatchlistSignal.status == "ACTIVE")
            .order_by(desc(WatchlistSignal.created_at))
        ).all()
    )
    seen: set[tuple[int, str]] = set()
    expired = 0
    for s in active_signals:
        key = (s.market_id, s.side)
        if key in seen:
            s.status = "EXPIRED"
            db.add(s)
            expired += 1
        else:
            seen.add(key)
    db.commit()

    return {"closed_trades": closed, "expired_signals": expired}


@router.post("/run-scan")
def post_run_scan():
    trigger_scan()
    return {"queued": True, "job": "scan"}


@router.post("/run-research")
def post_run_research():
    trigger_research()
    return {"queued": True, "job": "research"}


@router.post("/run-prediction")
def post_run_prediction():
    trigger_prediction()
    return {"queued": True, "job": "prediction"}


@router.post("/run-cycle")
def post_run_cycle():
    trigger_cycle()
    return {"queued": True, "job": "cycle"}


@router.post("/pause")
def post_pause(db: Session = Depends(get_session)):
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        raise HTTPException(500, "Settings not initialized")
    row.bot_paused = True
    db.add(row)
    db.commit()
    return {"paused": True}


@router.post("/resume")
def post_resume(db: Session = Depends(get_session)):
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        raise HTTPException(500, "Settings not initialized")
    row.bot_paused = False
    db.add(row)
    db.commit()
    return {"paused": False}


@router.post("/kill-switch")
def post_kill_switch():
    STOP_FILE.touch(exist_ok=True)
    return {"kill_switch": True}


@router.post("/clear-kill-switch")
def post_clear_kill_switch():
    try:
        STOP_FILE.unlink(missing_ok=True)
    except TypeError:
        # Older Python: no missing_ok
        if STOP_FILE.exists():
            STOP_FILE.unlink()
    return {"kill_switch": False}


@router.get("/settings")
def get_settings_route(db: Session = Depends(get_session)):
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        raise HTTPException(500, "Settings not initialized")
    return {
        "scan_interval_minutes": row.scan_interval_minutes,
        "max_markets_to_research": row.max_markets_to_research,
        "min_edge": row.min_edge,
        "min_confidence": row.min_confidence,
        "starting_balance": row.starting_balance,
        "max_position_pct": row.max_position_pct,
        "max_total_exposure_pct": row.max_total_exposure_pct,
        "max_concurrent_positions": row.max_concurrent_positions,
        "daily_loss_limit_pct": row.daily_loss_limit_pct,
        "max_drawdown_pct": row.max_drawdown_pct,
        "watchlist_min_edge": row.watchlist_min_edge,
        "watchlist_confidence_threshold": row.watchlist_confidence_threshold,
        "watchlist_expiration_hours": row.watchlist_expiration_hours,
        "cooldown_minutes": row.cooldown_minutes,
        "daily_llm_budget": row.daily_llm_budget,
        "input_cost_per_million_tokens": row.input_cost_per_million_tokens,
        "output_cost_per_million_tokens": row.output_cost_per_million_tokens,
        "block_llm_when_budget_exceeded": row.block_llm_when_budget_exceeded,
        "allow_scale_in": row.allow_scale_in,
        "scale_in_min_edge_improvement": row.scale_in_min_edge_improvement,
        "max_positions_per_market": row.max_positions_per_market,
        "min_yes_price": row.min_yes_price,
        "max_yes_price": row.max_yes_price,
        "base_kelly_fraction": row.base_kelly_fraction,
        "base_trust_weight": row.base_trust_weight,
        "max_trust_weight": row.max_trust_weight,
        "trust_sample_k": row.trust_sample_k,
        "category_skip_min_resolved": row.category_skip_min_resolved,
        "divergence_min_gap": row.divergence_min_gap,
        "quant_enabled": row.quant_enabled,
        "quant_strategy": row.quant_strategy,
        "quant_index": row.quant_index,
        "quant_bond": row.quant_bond,
        "quant_vol_target": row.quant_vol_target,
        "quant_vol_cap": row.quant_vol_cap,
        "quant_top_n": row.quant_top_n,
        "quant_cost_bps": row.quant_cost_bps,
        "crypto_enabled": row.crypto_enabled,
        "crypto_top_n": row.crypto_top_n,
        "crypto_hurdle_apr": row.crypto_hurdle_apr,
        "crypto_per_position_pct": row.crypto_per_position_pct,
        "crypto_fee_bps": row.crypto_fee_bps,
        "crypto_universe": row.crypto_universe,
        "bot_paused": row.bot_paused,
    }


@router.post("/settings")
def post_settings(payload: dict = Body(...), db: Session = Depends(get_session)):
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        raise HTTPException(500, "Settings not initialized")
    editable = {
        "scan_interval_minutes": int,
        "max_markets_to_research": int,
        "min_edge": float,
        "min_confidence": float,
        "starting_balance": float,
        "max_position_pct": float,
        "max_total_exposure_pct": float,
        "max_concurrent_positions": int,
        "daily_loss_limit_pct": float,
        "max_drawdown_pct": float,
        "watchlist_min_edge": float,
        "watchlist_confidence_threshold": float,
        "watchlist_expiration_hours": int,
        "cooldown_minutes": int,
        "daily_llm_budget": float,
        "input_cost_per_million_tokens": float,
        "output_cost_per_million_tokens": float,
        "block_llm_when_budget_exceeded": bool,
        "allow_scale_in": bool,
        "scale_in_min_edge_improvement": float,
        "max_positions_per_market": int,
        "min_yes_price": float,
        "max_yes_price": float,
        "base_kelly_fraction": float,
        "base_trust_weight": float,
        "max_trust_weight": float,
        "trust_sample_k": float,
        "category_skip_min_resolved": int,
        "divergence_min_gap": float,
        "quant_enabled": bool,
        "quant_strategy": str,
        "quant_index": str,
        "quant_bond": str,
        "quant_vol_target": float,
        "quant_vol_cap": float,
        "quant_top_n": int,
        "quant_cost_bps": float,
        "crypto_enabled": bool,
        "crypto_top_n": int,
        "crypto_hurdle_apr": float,
        "crypto_per_position_pct": float,
        "crypto_fee_bps": float,
        "crypto_universe": str,
        "bot_paused": bool,
    }
    for key, caster in editable.items():
        if key in payload and payload[key] is not None:
            try:
                setattr(row, key, caster(payload[key]))
            except (TypeError, ValueError):
                raise HTTPException(400, f"Invalid value for {key}")
    db.add(row)
    db.commit()
    return {"ok": True}
