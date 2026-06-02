"""Quant engine — orchestrates backtest + live paper rebalancing.

The live paper trader calls the SAME `compute_signals` the backtester uses, so
the month of paper trading is a faithful forward test of the validated logic
(catching bugs, data gaps, and fill realism — not re-discovering the edge).
"""

from __future__ import annotations

import datetime as dt
import json

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from src.models import (
    BacktestResult,
    BotSettings,
    StockAccount,
    StockEquitySnapshot,
    StockPosition,
    StockSignal,
    StockTrade,
)
from src.quant.backtest import run_backtest
from src.quant.data import fetch_panel
from src.quant.strategy import DEFAULT_UNIVERSE, TVTREND_UNIVERSE, StrategyParams, compute_signals
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)

REBALANCE_MIN_TRADE = 0.005  # ignore target/actual gaps under 0.5% of equity


def _settings(db: Session) -> BotSettings:
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        row = BotSettings()
        db.add(row); db.commit(); db.refresh(row)
    return row


def _params(s: BotSettings) -> StrategyParams:
    return StrategyParams(
        name=(s.quant_strategy or "tvtrend"),
        index=(s.quant_index or "QQQ"),
        bond=(s.quant_bond or "IEF"),
        vol_target=float(s.quant_vol_target or 0.16),
        vol_cap=float(s.quant_vol_cap or 2.0),
        top_n=int(s.quant_top_n or 5),
        cost_bps=float(s.quant_cost_bps or 5.0),
    )


def _universe(s: BotSettings) -> list[str]:
    # SPY is always included so the backtest's SPY benchmark resolves (it is NOT
    # traded by tvtrend, which only uses index+bond — it's the benchmark column).
    raw = (s.quant_universe or "").strip()
    if raw:
        u = [t.strip().upper() for t in raw.split(",") if t.strip()]
        for extra in ("SPY", "BIL"):
            if extra not in u:
                u.append(extra)
        return u
    if (s.quant_strategy or "tvtrend") == "tvtrend":
        u = [(s.quant_index or "QQQ").upper(), (s.quant_bond or "IEF").upper(), "SPY", "BIL"]
        return list(dict.fromkeys(u))
    return list(dict.fromkeys(list(DEFAULT_UNIVERSE) + ["SPY"]))


# ---------------------------------------------------------------- backtest ----

def run_backtest_and_store(db: Session, years: float = 27.0) -> BacktestResult | None:
    s = _settings(db)
    universe = _universe(s)
    panel = fetch_panel(universe, years=years)
    if panel.T < 300:
        log.warning("Backtest aborted: insufficient data (%d days)", panel.T)
        return None
    res = run_backtest(panel, _params(s))
    if "error" in res:
        log.warning("Backtest error: %s", res["error"])
        return None
    row = BacktestResult(
        config_json=json.dumps({"universe": universe, "top_n": s.quant_top_n, "cost_bps": s.quant_cost_bps}),
        start_ts=res["start"], end_ts=res["end"], n_days=res["n_days"],
        avg_turnover=res["avg_turnover"],
        cagr=res["full"]["cagr"], vol=res["full"]["vol"], sharpe=res["full"]["sharpe"],
        sortino=res["full"]["sortino"], max_drawdown=res["full"]["max_drawdown"], calmar=res["full"]["calmar"],
        oos_cagr=res["oos"]["cagr"], oos_sharpe=res["oos"]["sharpe"],
        bench_cagr=res["benchmark_full"]["cagr"], bench_sharpe=res["benchmark_full"]["sharpe"],
        bench_max_drawdown=res["benchmark_full"]["max_drawdown"],
        curve_json=json.dumps(res["curve"]),
    )
    db.add(row); db.commit(); db.refresh(row)
    log.info("Backtest stored: CAGR %.2f%% Sharpe %.2f MaxDD %.2f%% (OOS CAGR %.2f%%)",
             res["full"]["cagr"]*100, res["full"]["sharpe"], res["full"]["max_drawdown"]*100, res["oos"]["cagr"]*100)
    return row


# ------------------------------------------------------------ paper trading ----

def _account(db: Session, s: BotSettings) -> StockAccount:
    acc = db.scalar(select(StockAccount).limit(1))
    if acc is None:
        bal = float(s.quant_starting_balance or 10_000.0)
        acc = StockAccount(starting_balance=bal, cash=bal, equity=bal, peak_equity=bal)
        db.add(acc); db.commit(); db.refresh(acc)
    return acc


def _positions_map(db: Session) -> dict[str, StockPosition]:
    return {p.ticker: p for p in db.scalars(select(StockPosition)).all()}


def _mark_to_market(db: Session, acc: StockAccount, latest_price: dict[str, float]) -> None:
    positions = db.scalars(select(StockPosition)).all()
    holdings_mv = 0.0
    unreal = 0.0
    for p in positions:
        px = latest_price.get(p.ticker, p.current_price)
        p.current_price = px
        p.market_value = p.shares * px
        p.unrealized_pnl = (px - p.avg_price) * p.shares
        holdings_mv += p.market_value
        unreal += p.unrealized_pnl
        db.add(p)
    acc.invested = holdings_mv
    acc.equity = acc.cash + holdings_mv
    acc.unrealized_pnl = unreal
    if acc.equity > acc.peak_equity:
        acc.peak_equity = acc.equity
    if acc.peak_equity > 0:
        dd = (acc.peak_equity - acc.equity) / acc.peak_equity
        if dd > acc.max_drawdown:
            acc.max_drawdown = dd
    acc.last_updated = local_now()
    db.add(acc)
    db.commit()


def _is_new_month(last: dt.datetime | None, now: dt.datetime) -> bool:
    if last is None:
        return True
    return (last.year, last.month) != (now.year, now.month)


def _due_for_rebalance(strategy: str, last: dt.datetime | None, now: dt.datetime) -> bool:
    if last is None:
        return True
    if strategy == "tvtrend":
        return (now - last).total_seconds() >= 5 * 86400  # weekly
    return _is_new_month(last, now)


def run_quant_paper_step(force_rebalance: bool = False) -> dict:
    """Daily step: fetch prices, mark to market, snapshot equity, and rebalance
    on a fresh calendar month (or when forced)."""
    from src.database import session_scope

    with session_scope() as db:
        s = _settings(db)
        if not s.quant_enabled and not force_rebalance:
            return {"skipped": "quant disabled"}
        universe = _universe(s)
        params = _params(s)

        # ~2y of data is plenty for 252d + 200d SMA lookbacks.
        panel = fetch_panel(universe, years=2.5)
        if panel.T < 260:
            log.warning("Quant step: insufficient data (%d days)", panel.T)
            return {"error": "insufficient data"}

        i = panel.T - 1
        latest_price = {t: float(panel.prices[i, j]) for j, t in enumerate(panel.tickers)}
        acc = _account(db, s)
        if acc.paper_start_date is None:
            acc.paper_start_date = local_now()
            db.add(acc); db.commit()

        # Mark current book to today's prices first.
        _mark_to_market(db, acc, latest_price)

        now = local_now()
        did_rebalance = False
        if force_rebalance or _due_for_rebalance(params.name, acc.last_rebalance_at, now):
            sigset = compute_signals(panel, i, params)
            # Persist the signal set (replace prior).
            db.execute(delete(StockSignal))
            for sig in sigset.signals:
                db.add(StockSignal(
                    rebalance_at=now, ticker=sig.ticker,
                    momentum_score=0.0 if sig.momentum_score != sig.momentum_score else sig.momentum_score,
                    vol_annual=0.0 if sig.vol_annual != sig.vol_annual else sig.vol_annual,
                    above_sma=sig.above_sma,
                    abs_momentum=0.0 if sig.abs_momentum != sig.abs_momentum else sig.abs_momentum,
                    eligible=sig.eligible, selected=sig.selected, weight=sig.weight,
                ))
            db.commit()
            _rebalance(db, acc, sigset.weights(), latest_price, params)
            acc.last_rebalance_at = now
            db.add(acc); db.commit()
            did_rebalance = True
            _mark_to_market(db, acc, latest_price)

        # Daily equity snapshot — at most one per calendar day. Also accrue
        # one day of margin financing when the book is leveraged (cash < 0).
        start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        existing_today = db.scalar(
            select(StockEquitySnapshot).where(StockEquitySnapshot.taken_at >= start_of_day).limit(1)
        )
        if existing_today is None:
            if acc.cash < 0:
                # daily T-bill rate from BIL + 1%/yr borrow spread
                rf_daily = 0.04 / 252
                if "BIL" in panel.tickers:
                    bj = panel.tickers.index("BIL")
                    if i >= 1 and panel.prices[i - 1, bj] > 0:
                        rf_daily = max(0.0, float(panel.prices[i, bj] / panel.prices[i - 1, bj] - 1.0))
                financing = abs(acc.cash) * (rf_daily + 0.01 / 252)
                acc.cash -= financing
                db.add(acc); db.commit()
                _mark_to_market(db, acc, latest_price)
            db.add(StockEquitySnapshot(
                equity=acc.equity, cash=acc.cash, invested=acc.invested, drawdown=acc.max_drawdown,
            ))
            db.commit()
        return {"rebalanced": did_rebalance, "equity": acc.equity, "positions": len(_positions_map(db))}


def _rebalance(db: Session, acc: StockAccount, target_w: dict[str, float],
               price: dict[str, float], params: StrategyParams) -> None:
    """Move the book toward target weights via paper trades."""
    equity = acc.equity
    cost_rate = params.cost_bps / 10000.0
    positions = _positions_map(db)
    tickers = set(target_w) | set(positions)

    for t in sorted(tickers):
        px = price.get(t)
        if not px or px <= 0:
            continue
        cur_shares = positions[t].shares if t in positions else 0.0
        cur_val = cur_shares * px
        tgt_val = target_w.get(t, 0.0) * equity
        delta_val = tgt_val - cur_val
        if abs(delta_val) < REBALANCE_MIN_TRADE * equity:
            continue
        delta_shares = delta_val / px
        side = "BUY" if delta_shares > 0 else "SELL"
        trade_value = abs(delta_shares) * px
        cost = trade_value * cost_rate

        # cash + realized accounting
        if side == "BUY":
            acc.cash -= (trade_value + cost)
        else:
            acc.cash += (trade_value - cost)
            if t in positions:
                acc.realized_pnl += (px - positions[t].avg_price) * abs(delta_shares)

        db.add(StockTrade(ticker=t, side=side, shares=abs(delta_shares), price=px,
                          value=trade_value, cost=cost, reason="rebalance"))

        new_shares = cur_shares + delta_shares
        if t in positions:
            pos = positions[t]
            if side == "BUY":
                # weighted avg cost up
                total_cost = pos.avg_price * cur_shares + px * delta_shares
                pos.avg_price = total_cost / new_shares if new_shares else px
            pos.shares = new_shares
            pos.current_price = px
            pos.target_weight = target_w.get(t, 0.0)
            pos.updated_at = local_now()
            if abs(new_shares) < 1e-6:
                db.delete(pos)
                del positions[t]
            else:
                db.add(pos)
        elif new_shares > 1e-6:
            db.add(StockPosition(ticker=t, shares=new_shares, avg_price=px, current_price=px,
                                 target_weight=target_w.get(t, 0.0), market_value=new_shares * px))
    db.add(acc)
    db.commit()
    log.info("Quant rebalanced: targets=%s", {k: round(v, 3) for k, v in target_w.items()})
