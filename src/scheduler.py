from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy import func, select, update

from src.config import get_settings
from src.database import session_scope
from src.models import BotSettings, Market, PaperTrade, Prediction, ResearchBrief, WatchlistSignal
from src.paper_trading.paper_trade_engine import (
    mark_to_market,
    open_trade,
    settle_expired,
    settle_resolved_markets,
)
from src.paper_trading.performance_metrics import snapshot_performance
from src.prediction.calibration import shrink_probability
from src.prediction.drift import capture_due_checkpoints, capture_resolution_drift
from src.prediction.edge_calculator import is_tradeable, net_edge_for_side, pick_side, signed_edge_for_side
from src.prediction.probability_estimator import estimate
from src.prediction.resolver import resolve_closed_trades, resolve_expired_markets, resolve_prediction
from src.research.brief_generator import generate_brief
from src.risk.validate_risk import RiskDecision, kill_switch_active, validate_and_size
from src.scanners import scan_all
from src.scanners.divergence import detect_divergences, diverging_market_ids
from src.utils.logging import get_logger
from src.utils.time import get_local_tz, local_now

log = get_logger(__name__)

_scheduler: Optional[BackgroundScheduler] = None
_state = {
    "last_cycle_at": None,
    "last_error": None,
}


def get_scheduler() -> BackgroundScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = BackgroundScheduler(timezone=get_local_tz())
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
        next_run_time=local_now(),
    )
    # Fast loop: re-fetch prices and mark open positions to market every 2 min
    # so the dashboard cards (daily P/L, unrealized, balance) move continuously.
    scheduler.add_job(
        run_quick_refresh,
        trigger=IntervalTrigger(minutes=2),
        id="quick_refresh",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    # v1.5: analytics maintenance — drift checkpoints + outcome resolution.
    # Cheap (no LLM); piggy-backs on already-fresh market data.
    scheduler.add_job(
        run_analytics_maintenance,
        trigger=IntervalTrigger(minutes=5),
        id="analytics_maintenance",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    # v3: quant equities paper trader — once a day (marks book to market, takes
    # an equity snapshot, rebalances on a fresh calendar month). Runs every 12h
    # so it self-heals if a run is missed; snapshot/rebalance are idempotent
    # within a day/month.
    scheduler.add_job(
        run_quant_daily,
        trigger=IntervalTrigger(hours=12),
        id="quant_daily",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        next_run_time=local_now(),
    )
    # v4: crypto funding-carry harvest every 4h (accrual stays current; rebalance
    # is weekly inside the step). Keyless OKX public data.
    scheduler.add_job(
        run_crypto_harvest,
        trigger=IntervalTrigger(hours=4),
        id="crypto_harvest",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        next_run_time=local_now(),
    )
    scheduler.start()
    log.info("Scheduler started; full cycle every %d min, quick refresh every 2 min, analytics every 5 min", minutes)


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
        # Detect cross-platform mispricing right after scanning, while prices
        # are fresh. Cheap, no LLM.
        try:
            detect_divergences(db)
        except Exception as exc:
            log.warning("Divergence detection failed (non-fatal): %s", exc)
        return len(rows)


def _research_priority(db, markets: list, diverging: set[int]) -> list:
    """Rank markets for research by EXPECTED MISPRICING, not raw liquidity.

    A senior-quant correction: opportunity_score ranks by volume, i.e. it
    feeds the most EFFICIENT markets to the forecaster — exactly where edge is
    least likely. We instead prioritize:
      1. Cross-platform divergence (real structural mispricing) — big boost.
      2. Recent large price moves (drift) — the market is unsettled, news is
         being absorbed, a fresh read can land.
      3. Moderate liquidity — enough to be real, not so much it's perfectly
         efficient (we softly penalize the very highest-volume names).
    """
    from src.models import PredictionDrift

    def recent_abs_drift(market_id: int) -> float:
        val = db.scalar(
            select(func.max(PredictionDrift.drift_absolute)).where(
                PredictionDrift.market_id == market_id
            )
        )
        return float(val or 0.0)

    scored = []
    for m in markets:
        base = float(m.opportunity_score or 0.0)
        # Compress raw opportunity (liquidity) with a log so it informs but
        # doesn't dominate; mispricing signals lead.
        import math
        liquidity_term = math.log1p(max(0.0, base))
        divergence_term = 5.0 if m.id in diverging else 0.0
        drift_term = 3.0 * recent_abs_drift(m.id)
        score = divergence_term + drift_term + 0.5 * liquidity_term
        scored.append((score, m))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [m for _, m in scored]


def _cooldown_cutoff(db) -> datetime:
    bot = _get_bot_settings(db)
    return local_now() - timedelta(minutes=max(0, bot.cooldown_minutes))


def _has_recent_brief(db, market_id: int, cutoff: datetime) -> bool:
    latest = db.scalar(
        select(func.max(ResearchBrief.created_at)).where(ResearchBrief.market_id == market_id)
    )
    return latest is not None and latest >= cutoff


def _has_recent_prediction(db, market_id: int, cutoff: datetime) -> bool:
    latest = db.scalar(
        select(func.max(Prediction.created_at)).where(Prediction.market_id == market_id)
    )
    return latest is not None and latest >= cutoff


def run_research_step(max_markets: Optional[int] = None) -> int:
    """Generate research briefs for the top N markets. Skips markets briefed within cooldown."""
    settings = get_settings()
    n = max_markets if max_markets is not None else settings.MAX_MARKETS_TO_RESEARCH
    created = 0
    with session_scope() as db:
        cutoff = _cooldown_cutoff(db)
        # Pull a wide candidate set, then rank by expected-mispricing rather
        # than raw liquidity.
        candidates = list(
            db.scalars(select(Market).order_by(Market.opportunity_score.desc()).limit(n * 8)).all()
        )
        diverging = diverging_market_ids(db)
        rows = _research_priority(db, candidates, diverging)
        for m in rows:
            if created >= n:
                break
            if _has_recent_brief(db, m.id, cutoff):
                log.debug("Skip brief (cooldown) market=%s", m.id)
                continue
            try:
                generate_brief(db, m)
                created += 1
            except Exception as exc:
                log.exception("Research failed for market %s: %s", m.id, exc)
    log.info("run_research_step: created %d briefs", created)
    return created


def run_prediction_step(max_markets: Optional[int] = None) -> int:
    """Run LLM probability estimates for the latest briefs. Skips markets predicted within cooldown."""
    settings = get_settings()
    n = max_markets if max_markets is not None else settings.MAX_MARKETS_TO_RESEARCH
    count = 0
    with session_scope() as db:
        cutoff = _cooldown_cutoff(db)
        # latest brief per market, top N (we over-fetch since some will be filtered)
        briefs = list(
            db.scalars(
                select(ResearchBrief).order_by(ResearchBrief.created_at.desc()).limit(n * 3)
            ).all()
        )
        seen_markets: set[int] = set()
        for brief in briefs:
            if count >= n:
                break
            if brief.market_id in seen_markets:
                continue  # use only the newest brief per market in this batch
            seen_markets.add(brief.market_id)
            if _has_recent_prediction(db, brief.market_id, cutoff):
                log.debug("Skip prediction (cooldown) market=%s", brief.market_id)
                continue
            market = db.get(Market, brief.market_id)
            if market is None:
                continue
            try:
                result = estimate(market, brief)
                # Calibration shrinkage: blend Claude's raw estimate toward the
                # market price by how much trust this category has earned.
                shrink = shrink_probability(
                    db,
                    category=market.category or "other",
                    raw_probability=float(result.estimated_probability),
                    market_probability=float(market.yes_price or 0.0),
                    confidence=float(result.confidence),
                )
                pred = Prediction(
                    market_id=market.id,
                    brief_id=brief.id,
                    estimated_probability=result.estimated_probability,  # RAW — for calibration
                    confidence=result.confidence,
                    reasoning_summary=result.reasoning_summary,
                    bull_case=result.main_bull_case,
                    bear_case=result.main_bear_case,
                    uncertainties_json=__import__("json").dumps(result.key_uncertainties),
                    model=get_settings().ANTHROPIC_MODEL,
                    category=market.category or "other",
                    initial_market_probability=float(market.yes_price or 0.0),
                    effective_probability=shrink.effective_probability,  # SHRUNK — for trading
                    trust_weight=shrink.trust_weight,
                )
                db.add(pred)
                db.commit()
                db.refresh(pred)
                log.info(
                    "Prediction market=%s raw=%.3f mkt=%.3f -> effective=%.3f (trust=%.2f, n=%d, brier=%.3f)",
                    market.id, result.estimated_probability, market.yes_price,
                    shrink.effective_probability, shrink.trust_weight,
                    shrink.n_resolved, shrink.category_brier,
                )

                decision: RiskDecision = validate_and_size(db, pred, market)
                if decision.approved:
                    trade = open_trade(db, market, pred, decision)
                    log.info("Trade opened: %s", decision.reason)
                    _maybe_promote_watchlist(db, market.id, decision.side, trade.id)
                else:
                    log.info(
                        "Trade SKIPPED for market %s (%s): %s",
                        market.id, market.source, decision.reason,
                    )
                    _maybe_create_watchlist_signal(db, market, pred, decision.reason)
                count += 1
            except Exception as exc:
                log.exception("Prediction failed for market %s: %s", market.id, exc)

        # Single mark-to-market refresh after the loop (instead of one per
        # trade open/close, which was N×N and racy).
        mark_to_market(db)
    return count


def _get_bot_settings(db) -> BotSettings:
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        row = BotSettings()
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _maybe_create_watchlist_signal(db, market: Market, pred: Prediction, skip_reason: str) -> None:
    """Upsert a watchlist signal for the (market, side) pair if it meets softer thresholds.

    If an ACTIVE signal already exists for this (market_id, side), it is updated
    in place (refreshed edge/confidence/probabilities and expires_at extended).
    Otherwise a new ACTIVE row is created. Watchlist signals are informational
    ONLY and never become paper trades automatically.
    """
    bot = _get_bot_settings(db)
    # Watchlist evaluates on the same shrunk probability and net edge the
    # trade gate uses, so a signal reflects a real (post-cost) opportunity.
    p_used = float(getattr(pred, "effective_probability", 0.0) or 0.0) or float(pred.estimated_probability)
    side = pick_side(p_used, market.yes_price)
    edge = net_edge_for_side(p_used, market.yes_price, market.no_price, side)

    if edge < bot.watchlist_min_edge or pred.confidence < bot.watchlist_confidence_threshold:
        return

    now = local_now()
    expires = now + timedelta(hours=max(1, bot.watchlist_expiration_hours))

    existing = db.scalar(
        select(WatchlistSignal).where(
            WatchlistSignal.market_id == market.id,
            WatchlistSignal.side == side,
            WatchlistSignal.status == "ACTIVE",
        )
    )

    if existing is not None:
        existing.market_title = market.question
        existing.platform = market.source
        existing.market_probability = market.yes_price
        existing.estimated_probability = pred.estimated_probability
        existing.edge = edge
        existing.confidence = pred.confidence
        existing.bullish_summary = pred.bull_case or ""
        existing.bearish_summary = pred.bear_case or ""
        existing.reasoning_summary = pred.reasoning_summary or ""
        existing.skip_reason = skip_reason
        existing.expires_at = expires
        existing.category = market.category or "other"
        db.add(existing)
        db.commit()
        log.info(
            "Watchlist refreshed (in place). market=%s side=%s edge=%.3f conf=%.2f",
            market.id, side, edge, pred.confidence,
        )
        return

    signal = WatchlistSignal(
        market_id=market.id,
        market_title=market.question,
        platform=market.source,
        side=side,
        market_probability=market.yes_price,
        estimated_probability=pred.estimated_probability,
        edge=edge,
        confidence=pred.confidence,
        bullish_summary=pred.bull_case or "",
        bearish_summary=pred.bear_case or "",
        reasoning_summary=pred.reasoning_summary or "",
        skip_reason=skip_reason,
        created_at=now,
        expires_at=expires,
        status="ACTIVE",
        promoted_to_trade=False,
        category=market.category or "other",
    )
    db.add(signal)
    db.commit()
    log.info(
        "Added to watchlist instead of paper trade. market=%s side=%s edge=%.3f conf=%.2f reason=%s",
        market.id, side, edge, pred.confidence, skip_reason,
    )


def _maybe_promote_watchlist(db, market_id: int, side: str, paper_trade_id: int) -> None:
    """When a trade opens, mark only same-side ACTIVE watchlist signals for the
    market as promoted. Opposite-side signals (e.g. holding YES, signal was NO)
    remain ACTIVE and informational.
    """
    rows = list(
        db.scalars(
            select(WatchlistSignal).where(
                WatchlistSignal.market_id == market_id,
                WatchlistSignal.side == side,
                WatchlistSignal.status == "ACTIVE",
                WatchlistSignal.promoted_to_trade.is_(False),
            )
        ).all()
    )
    if not rows:
        return
    for sig in rows:
        sig.promoted_to_trade = True
        sig.paper_trade_id = paper_trade_id
        sig.status = "PROMOTED"
        db.add(sig)
    db.commit()
    log.info(
        "Promoted %d watchlist signal(s) for market %s side %s to trade %s",
        len(rows), market_id, side, paper_trade_id,
    )


def expire_watchlist_signals() -> int:
    """Mark expired active signals as EXPIRED. Called from the full cycle."""
    now = local_now()
    with session_scope() as db:
        result = db.execute(
            update(WatchlistSignal)
            .where(
                WatchlistSignal.status == "ACTIVE",
                WatchlistSignal.expires_at <= now,
            )
            .values(status="EXPIRED")
        )
        n = result.rowcount or 0
    if n:
        log.info("Expired %d watchlist signal(s)", n)
    return n


def run_analytics_maintenance() -> None:
    """Cheap, frequent maintenance: capture drift checkpoints and resolve
    expired / closed predictions. No LLM, no scans, no new trades.
    """
    try:
        with session_scope() as db:
            capture_due_checkpoints(db)
            resolve_expired_markets(db)
            resolve_closed_trades(db)
    except Exception as exc:
        log.exception("Analytics maintenance failed: %s", exc)


def run_quant_daily() -> None:
    """Daily equities paper-trade step (mark-to-market, snapshot, monthly rebalance)."""
    try:
        from src.quant.engine import run_quant_paper_step
        result = run_quant_paper_step()
        log.info("Quant daily step: %s", result)
    except Exception as exc:
        log.exception("Quant daily step failed: %s", exc)


def run_crypto_harvest() -> None:
    """Crypto funding-carry step: refresh funding board, accrue funding on open
    positions, rebalance weekly. Runs every few hours so accrual stays current."""
    try:
        from src.crypto.engine import run_crypto_harvest_step
        result = run_crypto_harvest_step()
        log.info("Crypto harvest step: %s", result)
    except Exception as exc:
        log.exception("Crypto harvest step failed: %s", exc)


def run_quick_refresh() -> None:
    """Fast loop: re-scan, settle resolved/expired markets, mark to market.

    No research, no LLM, no new trades. Detects markets that Polymarket has
    resolved early (e.g. team eliminated, election called) and closes our
    open positions at the final price — without this, those trades would sit
    open until their nominal expires_at.
    """
    try:
        if _is_paused():
            return
        with session_scope() as db:
            scan_all(db)
            settle_resolved_markets(db)
            settle_expired(db)
            mark_to_market(db)
    except Exception as exc:
        log.exception("Quick refresh failed: %s", exc)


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
            expire_watchlist_signals()
            with session_scope() as db:
                settle_expired(db)
                mark_to_market(db)
                snapshot_performance(db)
                row = db.scalar(select(BotSettings).limit(1))
                if row:
                    row.last_cycle_at = local_now()
                    db.add(row)
        except Exception as exc:
            log.exception("Bookkeeping step failed: %s", exc)
            _state["last_error"] = f"bookkeeping: {exc}"
    finally:
        _state["last_cycle_at"] = local_now()
        log.info("Full cycle done")


# ---------- one-shot triggers ----------


def trigger(job_fn, name: str) -> None:
    sched = get_scheduler()
    sched.add_job(job_fn, id=f"oneshot-{name}-{local_now().timestamp()}", max_instances=10)


def trigger_scan() -> None:
    trigger(run_scan_step, "scan")


def trigger_research() -> None:
    trigger(run_research_step, "research")


def trigger_prediction() -> None:
    trigger(run_prediction_step, "predict")


def trigger_cycle() -> None:
    trigger(run_full_cycle, "cycle")


def trigger_quant_rebalance() -> None:
    def _job():
        try:
            from src.quant.engine import run_quant_paper_step
            run_quant_paper_step(force_rebalance=True)
        except Exception as exc:
            log.exception("Quant rebalance failed: %s", exc)
    trigger(_job, "quant-rebalance")


def trigger_quant_backtest() -> None:
    def _job():
        try:
            from src.database import session_scope
            from src.quant.engine import run_backtest_and_store
            with session_scope() as db:
                run_backtest_and_store(db)
        except Exception as exc:
            log.exception("Quant backtest failed: %s", exc)
    trigger(_job, "quant-backtest")


def trigger_crypto_harvest() -> None:
    def _job():
        try:
            from src.crypto.engine import run_crypto_harvest_step
            run_crypto_harvest_step(force_rebalance=True)
        except Exception as exc:
            log.exception("Crypto harvest failed: %s", exc)
    trigger(_job, "crypto-harvest")


def trigger_crypto_backtest() -> None:
    def _job():
        try:
            from src.database import session_scope
            from src.crypto.engine import run_backtest_and_store
            with session_scope() as db:
                run_backtest_and_store(db)
        except Exception as exc:
            log.exception("Crypto backtest failed: %s", exc)
    trigger(_job, "crypto-backtest")
