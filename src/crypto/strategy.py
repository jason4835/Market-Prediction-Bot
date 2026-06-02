"""Cross-sectional funding-carry selection.

The edge is NOT holding one coin's funding blindly (some go negative). It's:
  1. Only harvest coins whose funding APR clears a hurdle that covers fees.
  2. Rotate into the HIGHEST-funding coins (cross-sectional), cap per coin.
  3. Exit a coin the moment its funding falls below the hurdle / goes negative.

Each selected coin is held delta-neutral (long spot + short perp), so there is
no price exposure — the return is the funding stream, nearly uncorrelated to
both crypto price and equities. Standalone it's modest; its value is as a
diversifier that lifts a blended portfolio's Sharpe.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.crypto.data import FundingQuote

DEFAULT_UNIVERSE = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "LTC"]


@dataclass
class CarryParams:
    top_n: int = 5
    # Backtests proved turnover is the killer: thin carry can't support churn.
    # Defaults are tuned for LOW turnover (hold-and-harvest), not rotation.
    hurdle_apr: float = 0.06         # only ENTER a coin if funding APR >= 6%
    keep_frac: float = 0.4           # KEEP a held coin until funding < hurdle*0.4 (hysteresis)
    rebalance_days: int = 7          # open/close at most weekly (accrual is continuous)
    per_position_pct: float = 0.25   # max notional per coin as fraction of equity
    fee_bps: float = 3.0             # per-leg maker fee assumption (limit orders)


def select_carry(quotes: list[FundingQuote], p: CarryParams,
                 held: set[str] | None = None) -> dict[str, float]:
    """Return {coin: target_notional_weight} with HYSTERESIS.

    Keep currently-held coins as long as their funding stays above
    hurdle*keep_frac (avoids churning out on small dips); fill the remaining
    slots from the top eligible coins (funding >= hurdle). Equal-weight, capped.
    """
    held = held or set()
    by_coin = {q.coin: q for q in quotes}
    keep = [c for c in held if c in by_coin and by_coin[c].funding_apr >= p.hurdle_apr * p.keep_frac]
    cand = sorted(
        [q for q in quotes if q.funding_apr >= p.hurdle_apr and q.coin not in keep],
        key=lambda q: q.funding_apr, reverse=True,
    )
    slots = max(0, p.top_n - len(keep))
    chosen = keep + [q.coin for q in cand[:slots]]
    if not chosen:
        return {}
    w = min(p.per_position_pct, 1.0 / len(chosen))
    return {c: w for c in chosen}
