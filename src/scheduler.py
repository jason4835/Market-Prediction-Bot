from __future__ import annotations

from datetime import datetime
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy import select

from src.config import get_settings
from src.database import session_scope
from src.models import BotSettings, Market, ResearchBrief
from src.paper_trading.paper_trade_engine import mark_to_market, open_trade, settle_expired
from src.paper_trading.performance_metrics import snapshot_performance
from src.prediction.edge_calculator import is_tradeable
from src.prediction.probability_estimator import estimate
from src.research.brief_generator import generate_brief
from src.risk.validate_risk import RiskDecision, kill_switch_active, validate_and_size
from src.scanners import scan_all
from src.utils.logging import get_logger
from src.models import Prediction

log = get_logger(__name__)

_scheduler: Optional[BackgroundScheduler] = None
_state = {
    "last_cycle_at": None,
    "last_error": None,
}


def get_scheduler() -> BackgroundScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = BackgroundScheduler(timezone="UTC")
    return _scheduler


def start_scheduler() -> None:
    scheduler = get_scheduler()
    if scheduler.running:
        return
    settings = get_settings()
    minutes = max(1, settings.SCAN_INTERVAL_MINUTES)
    scheduler.add_job(
        run_full_cycle,
        trigger=IntervalTrigger(minutes=minutes),
        id="full_cycle",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        next_run_time=datetime.utcnow(),
    )
    scheduler.start()
    log.info("Scheduler started; full cycle every %d min", minutes)


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
    _scheduler = None


def next_run_time() -> Optional[datetime]:
    sched = get_scheduler()
    try:
        job = sched.get_job("full_cycle")
        return job.next_run_time if job else None
    except Exception:
        return None


def status() -> dict:
    sched = get_scheduler()
    return {
        "scheduler_running": sched.running if sched else False,
        "kill_switch": kill_switch_active(),
        "last_cycle_at": _state["last_cycle_at"].isoformat() if _state["last_cycle_at"] else None,
        "next_cycle_at": next_run_time().isoformat() if next_run_time() else None,
        "last_error": _state["last_error"],
    }


# ---------- pipeline steps ----------


def _is_paused() -> bool:
    with session_scope() as db:
        row = db.scalar(select(BotSettings).limit(1))
        return bool(row and row.bot_paused)


def run_scan_step() -> int:
    with session_scope() as db:
        rows = scan_all(db)
        return len(rows)


def run_research_step(max_markets: Optional[int] = None) -> int:
    """Generate research briefs for the top N markets that don't already have one today."""
    settings = get_settings()
    n = max_markets if max_markets is not None else settings.MAX_MARKETS_TO_RESEARCH
    created = 0
    with session_scope() as db:
        rows = list(
            db.scalars(select(Market).order_by(Market.opportunity_score.desc()).limit(n)).all()
        )
        for m in rows:
            try:
                generate_brief(db, m)
                created += 1
            except Exception as exc:
                log.exception("Research failed for market %s: %s", m.id, exc)
    return created


def run_prediction_step(max_markets: Optional[int] = None) -> int:
    """Run LLM probability estimates for markets with a recent brief."""
    settings = get_settings()
    n = max_markets if max_markets is not None else settings.MAX_MARKETS_TO_RESEARCH
    count = 0
    with session_scope() as db:
        # latest brief per market, top N
        briefs = list(
            db.scalars(
                select(ResearchBrief).order_by(ResearchBrief.created_at.desc()).limit(n)
            ).all()
        )
        for brief in briefs:
            market = db.get(Market, brief.market_id)
            if market is None:
                continue
            try:
                result = estimate(market, brief)
                pred = Prediction(
                    market_id=market.id,
                    brief_id=brief.id,
                    estimated_probability=result.estimated_probability,
                    confidence=result.confidence,
                    reasoning_summary=result.reasoning_summary,
                    bull_case=result.main_bull_case,
                    bear_case=result.main_bear_case,
                    uncertainties_json=__import__("json").dumps(result.key_uncertainties),
                    model=get_settings().ANTHROPIC_MODEL,
                )
                db.add(pred)
                db.commit()
                db.refresh(pred)

                decision: RiskDecision = validate_and_size(db, pred, market)
                if decision.approved:
                    open_trade(db, market, pred, decision)
                    log.info("Trade opened: %s", decision.reason)
                else:
                    log.info("Trade skipped: %s", decision.reason)
                count += 1
            except Exception as exc:
                log.exception("Prediction failed for market %s: %s", market.id, exc)
    return count


def run_full_cycle() -> None:
    log.info("Full cycle starting")
    _state["last_error"] = None
    try:
        if _is_paused():
            log.info("Bot paused; skipping cycle")
            return
        try:
            run_scan_step()
        except Exception as exc:
            log.exception("Scan step failed: %s", exc)
            _state["last_error"] = f"scan: {exc}"

        try:
            run_research_step()
        except Exception as exc:
            log.exception("Research step failed: %s", exc)
            _state["last_error"] = f"research: {exc}"

        try:
            run_prediction_step()
        except Exception as exc:
            log.exception("Prediction step failed: %s", exc)
            _state["last_error"] = f"prediction: {exc}"

        try:
            with session_scope() as db:
                settle_expired(db)
                mark_to_market(db)
                snapshot_performance(db)
                row = db.scalar(select(BotSettings).limit(1))
                if row:
                    row.last_cycle_at = datetime.utcnow()
                    db.add(row)
        except Exception as exc:
            log.exception("Bookkeeping step failed: %s", exc)
            _state["last_error"] = f"bookkeeping: {exc}"
    finally:
        _state["last_cycle_at"] = datetime.utcnow()
        log.info("Full cycle done")


# ---------- one-shot triggers ----------


def trigger(job_fn, name: str) -> None:
    sched = get_scheduler()
    sched.add_job(job_fn, id=f"oneshot-{name}-{datetime.utcnow().timestamp()}", max_instances=10)


def trigger_scan() -> None:
    trigger(run_scan_step, "scan")


def trigger_research() -> None:
    trigger(run_research_step, "research")


def trigger_prediction() -> None:
    trigger(run_prediction_step, "predict")


def trigger_cycle() -> None:
    trigger(run_full_cycle, "cycle")
