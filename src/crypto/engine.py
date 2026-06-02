"""Crypto funding-carry engine — backtest + live paper harvest.

Paper accounting model (delta-neutral, so it's clean):
  Each carry position = long spot + short perp of equal notional. The two legs'
  PRICE P&L cancels, so the only P&L is the funding stream. Equity therefore
  equals cash = starting + cumulative funding received − cumulative fees. The
  spot collateralizes the perp short, so committed notional ≤ equity (unlevered).
"""

from __future__ import annotations

import datetime as dt
import json

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from src.crypto.data import PERIODS_PER_YEAR, fetch_current_funding, fetch_funding_history
from src.crypto.strategy import DEFAULT_UNIVERSE, CarryParams, select_carry
from src.models import (
    BotSettings,
    CryptoAccount,
    CryptoCarryPosition,
    CryptoEquitySnapshot,
    CryptoFundingSnapshot,
    CryptoTrade,
)
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)


def _settings(db: Session) -> BotSettings:
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        row = BotSettings(); db.add(row); db.commit(); db.refresh(row)
    return row


def _params(s: BotSettings) -> CarryParams:
    return CarryParams(
        top_n=int(s.crypto_top_n or 5),
        hurdle_apr=float(s.crypto_hurdle_apr or 0.04),
        per_position_pct=float(s.crypto_per_position_pct or 0.25),
        fee_bps=float(s.crypto_fee_bps or 10.0),
    )


def _universe(s: BotSettings) -> list[str]:
    raw = (s.crypto_universe or "").strip()
    if raw:
        return [c.strip().upper() for c in raw.split(",") if c.strip()]
    return list(DEFAULT_UNIVERSE)


# ----------------------------------------------------------------- backtest ----

def backtest_carry(db: Session) -> dict:
    """Backtest the cross-sectional carry over OKX funding history (~3 months).
    Signal = trailing-9-period (≈3-day) avg funding APR through t-1; hold coins
    above the hurdle, top-N, equal/capped weight; earn realized funding at t;
    pay fees on turnover."""
    s = _settings(db)
    p = _params(s)
    universe = _universe(s)

    hist = {c: dict(fetch_funding_history(c, 300)) for c in universe}
    all_times = sorted({t for c in universe for t in hist[c]})
    if len(all_times) < 30:
        return {"error": "insufficient funding history"}

    fee = p.fee_bps / 10000.0
    K = 9  # trailing periods for the selection signal (≈3 days)
    rebal_every = max(1, p.rebalance_days * 3)  # 3 funding periods/day
    eq = 1.0
    curve = []
    weights: dict[str, float] = {}
    per_apr = []
    for ti, t in enumerate(all_times):
        if ti < K:
            continue
        # accrue funding every period on currently-held coins
        port_r = sum(wt * hist[c][t] for c, wt in weights.items() if t in hist[c])
        cost = 0.0
        # rebalance only weekly, with hysteresis
        if (ti - K) % rebal_every == 0:
            sig = {}
            for c in universe:
                past = [hist[c][all_times[j]] for j in range(ti - K, ti) if all_times[j] in hist[c]]
                if len(past) >= 4:
                    sig[c] = (sum(past) / len(past)) * PERIODS_PER_YEAR
            keep = [c for c in weights if sig.get(c, -9) >= p.hurdle_apr * p.keep_frac]
            cand = sorted([c for c in sig if sig[c] >= p.hurdle_apr and c not in keep],
                          key=lambda c: sig[c], reverse=True)
            chosen = keep + cand[: max(0, p.top_n - len(keep))]
            w = min(p.per_position_pct, 1.0 / len(chosen)) if chosen else 0.0
            tgt = {c: w for c in chosen}
            changed = set(tgt) ^ set(weights)
            cost = sum(tgt.get(c, weights.get(c, 0.0)) for c in changed) * fee * 2  # two legs
            weights = tgt
        eq *= (1 + port_r - cost)
        per_apr.append(port_r * PERIODS_PER_YEAR)
        curve.append({"t": int(t), "eq": eq})

    if not curve:
        return {"error": "no periods"}
    import statistics
    days = (all_times[-1] - all_times[K]) / 1000 / 86400
    apr = (eq ** (365 / days) - 1) if days > 0 else 0.0
    rs = [curve[i]["eq"] / curve[i - 1]["eq"] - 1 for i in range(1, len(curve))]
    vol = statistics.pstdev(rs) * (PERIODS_PER_YEAR ** 0.5) if len(rs) > 1 else 0.0
    sharpe = (sum(rs) / len(rs) * PERIODS_PER_YEAR) / vol if vol > 0 else 0.0
    peak = 1.0; maxdd = 0.0
    for x in curve:
        peak = max(peak, x["eq"]); maxdd = min(maxdd, x["eq"] / peak - 1)
    pos = sum(1 for r in per_apr if r > 0) / len(per_apr)
    step = max(1, len(curve) // 400)
    return {
        "apr": apr, "vol": vol, "sharpe": sharpe, "max_drawdown": maxdd,
        "pct_periods_positive": pos, "n_periods": len(curve),
        "start": int(all_times[K]), "end": int(all_times[-1]),
        "curve": curve[::step],
        "universe": universe,
    }


def run_backtest_and_store(db: Session) -> dict | None:
    res = backtest_carry(db)
    if "error" in res:
        log.warning("Crypto backtest: %s", res["error"]); return None
    from src.models import CryptoBacktestResult
    row = CryptoBacktestResult(
        config_json=json.dumps({"universe": res["universe"]}),
        n_periods=res["n_periods"], apr=res["apr"], vol=res["vol"], sharpe=res["sharpe"],
        max_drawdown=res["max_drawdown"], pct_periods_positive=res["pct_periods_positive"],
        start_ts=res["start"], end_ts=res["end"], curve_json=json.dumps(res["curve"]),
    )
    db.add(row); db.commit()
    log.info("Crypto carry backtest: APR %.2f%% Sharpe %.2f maxDD %.2f%%",
             res["apr"]*100, res["sharpe"], res["max_drawdown"]*100)
    return res


# ----------------------------------------------------------- live paper harvest ----

def _account(db: Session, s: BotSettings) -> CryptoAccount:
    a = db.scalar(select(CryptoAccount).limit(1))
    if a is None:
        bal = float(s.crypto_starting_balance or 10_000.0)
        a = CryptoAccount(starting_balance=bal, cash=bal, equity=bal, peak_equity=bal)
        db.add(a); db.commit(); db.refresh(a)
    return a


def run_crypto_harvest_step(force_rebalance: bool = False) -> dict:
    """Every ~4h: snapshot the funding board, accrue funding on open positions,
    rebalance the carry selection."""
    from src.database import session_scope

    with session_scope() as db:
        s = _settings(db)
        if not s.crypto_enabled and not force_rebalance:
            return {"skipped": "crypto disabled"}
        p = _params(s)
        universe = _universe(s)
        quotes = fetch_current_funding(universe)
        if not quotes:
            return {"error": "no funding data"}
        quote_by_coin = {q.coin: q for q in quotes}
        now = local_now()

        acc = _account(db, s)
        if acc.paper_start_date is None:
            acc.paper_start_date = now; db.add(acc); db.commit()

        # Accrue funding on open positions (pro-rata since last accrual) — EVERY run.
        positions = list(db.scalars(select(CryptoCarryPosition).where(CryptoCarryPosition.status == "OPEN")).all())
        for pos in positions:
            q = quote_by_coin.get(pos.coin)
            if q is None:
                continue
            last = pos.last_accrual_at or pos.opened_at or now
            hours = max(0.0, (now - last).total_seconds() / 3600.0)
            periods = hours / 8.0
            earned = q.funding_rate * pos.notional * periods  # short perp collects + funding
            pos.accrued_funding += earned
            pos.current_funding_apr = q.funding_apr
            pos.last_accrual_at = now
            acc.cash += earned
            acc.realized_pnl += earned
            db.add(pos)
        db.add(acc); db.commit()

        held = {pos.coin for pos in positions}
        target = select_carry(quotes, p, held=held)

        # Refresh the funding board snapshot (latest only).
        db.execute(delete(CryptoFundingSnapshot))
        for q in sorted(quotes, key=lambda x: x.funding_apr, reverse=True):
            db.add(CryptoFundingSnapshot(
                coin=q.coin, inst_id=q.inst_id, funding_rate=q.funding_rate,
                funding_apr=q.funding_apr, mark_price=q.mark_price or 0.0,
                next_funding_time=q.next_funding_time or 0, selected=q.coin in target,
            ))
        db.commit()

        # Rebalance (open/close) only weekly — carry is hold-and-harvest, not
        # rotation. Turnover is the killer; we accrue continuously but trade rarely.
        due = force_rebalance or acc.last_rebalance_at is None or \
            (now - acc.last_rebalance_at).total_seconds() >= p.rebalance_days * 86400
        if due:
            fee = p.fee_bps / 10000.0
            for pos in positions:  # close positions no longer in target
                if pos.coin not in target:
                    exit_fee = pos.notional * fee * 2
                    acc.cash -= exit_fee; acc.fees_paid += exit_fee
                    pos.fees += exit_fee; pos.status = "CLOSED"; pos.closed_at = now
                    db.add(pos)
                    db.add(CryptoTrade(coin=pos.coin, action="CLOSE", notional=pos.notional,
                                       funding_apr=pos.current_funding_apr, fee=exit_fee))
            db.add(acc); db.commit()
            equity = acc.cash  # delta-neutral => equity == cash
            for coin, wt in target.items():  # open new selections
                if coin in held:
                    continue
                q = quote_by_coin.get(coin)
                if q is None:
                    continue
                notional = wt * equity
                if notional <= 0:
                    continue
                entry_fee = notional * fee * 2
                acc.cash -= entry_fee; acc.fees_paid += entry_fee
                db.add(CryptoCarryPosition(
                    coin=coin, inst_id=q.inst_id, notional=notional,
                    entry_funding_apr=q.funding_apr, current_funding_apr=q.funding_apr,
                    accrued_funding=0.0, fees=entry_fee, opened_at=now, last_accrual_at=now, status="OPEN",
                ))
                db.add(CryptoTrade(coin=coin, action="OPEN", notional=notional, funding_apr=q.funding_apr, fee=entry_fee))
            acc.last_rebalance_at = now
            db.add(acc); db.commit()

        # Recompute equity + drawdown + snapshot.
        acc.equity = acc.cash
        if acc.equity > acc.peak_equity:
            acc.peak_equity = acc.equity
        if acc.peak_equity > 0:
            dd = (acc.peak_equity - acc.equity) / acc.peak_equity
            acc.max_drawdown = max(acc.max_drawdown, dd)
        acc.last_run_at = now; acc.last_updated = now
        db.add(acc); db.commit()

        start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if db.scalar(select(CryptoEquitySnapshot).where(CryptoEquitySnapshot.taken_at >= start_of_day).limit(1)) is None:
            n_open = int(db.scalar(select(CryptoCarryPosition).where(CryptoCarryPosition.status == "OPEN").limit(1)) is not None)
            db.add(CryptoEquitySnapshot(equity=acc.equity, cash=acc.cash,
                                        n_positions=len(target), drawdown=acc.max_drawdown))
            db.commit()
        return {"equity": acc.equity, "positions": len(target), "quotes": len(quotes)}
