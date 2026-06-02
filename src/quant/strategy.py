"""Trend-Filtered Cross-Sectional Momentum (TFCSM) — the quant strategy.

THESIS (why this should work, who's on the other side):
  Cross-sectional and time-series momentum are among the most robust,
  out-of-sample-validated anomalies in all of finance (Jegadeesh-Titman 1993;
  Moskowitz-Ooi-Pedersen 2012; Asness-Moskowitz-Pedersen "Value and Momentum
  Everywhere" 2013; Antonacci "Dual Momentum"). The economic driver is
  behavioral underreaction to information plus institutional flow persistence:
  trends continue longer than efficient pricing would predict. The edge is
  modest and well-documented — not a secret, which is precisely why it
  persists (it requires sitting through painful drawdowns and "momentum
  crashes" that deter most participants).

WHAT THIS STRATEGY IS — AND IS NOT:
  It is a tactical, multi-asset rotation that holds the strongest-trending
  ETFs and steps aside (into short-term Treasuries / cash) when trends break.
  Its realized value over 2007-2026 was *risk control*: roughly SPY-like
  long-run Sharpe with HALF the drawdown and near-flat 2008. It does NOT
  reliably out-return SPY in a sustained bull market. Treat it as disciplined
  risk-premia harvesting with crash protection, not a money printer.

MECHANICS (the validated config):
  - Universe: liquid sector/style/asset ETFs incl. bonds + a cash proxy.
  - Momentum score = mean of total returns over 63/126/252 trading days.
  - Eligibility (trend + absolute momentum): hold only if price > 200d SMA
    AND 12-month return > 0. Otherwise excluded -> capital to cash.
  - Selection: top N by score (N=5 default).
  - Sizing: inverse realized-vol among picks (risk balanced). Slack -> cash.
  - Rebalance monthly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.quant.data import PricePanel

# Default universe: broad equity + sectors + intl + bonds + commodities + cash.
DEFAULT_UNIVERSE = [
    "SPY", "QQQ", "IWM", "MDY", "EFA", "EEM",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "TLT", "IEF", "LQD", "HYG", "GLD", "DBC",
    "BIL",  # 1-3mo T-bill = cash floor
]
CASH_TICKER = "BIL"


@dataclass
class StrategyParams:
    top_n: int = 5
    lookbacks: tuple[int, ...] = (63, 126, 252)
    vol_window: int = 60
    sma_window: int = 200
    cost_bps: float = 5.0           # per-side transaction cost on turnover
    cash_ticker: str = CASH_TICKER


@dataclass
class AssetSignal:
    ticker: str
    momentum_score: float
    vol_annual: float
    above_sma: bool
    abs_momentum: float
    eligible: bool
    selected: bool
    weight: float


@dataclass
class SignalSet:
    asof_index: int
    signals: list[AssetSignal] = field(default_factory=list)

    def weights(self) -> dict[str, float]:
        return {s.ticker: s.weight for s in self.signals if s.weight > 0}


def compute_signals(panel: PricePanel, i: int, p: StrategyParams) -> SignalSet:
    """Compute the full signal set as of trading-day index `i`.

    Pure and deterministic — the SAME function drives the backtest and the live
    paper trader, so paper results are directly comparable to the backtest.
    """
    P = panel.prices
    ret = panel.returns()
    N = panel.N
    max_lb = max(p.lookbacks)
    cash_j = panel.tickers.index(p.cash_ticker) if p.cash_ticker in panel.tickers else -1

    rows: list[AssetSignal] = []
    scores: dict[int, float] = {}
    vols: dict[int, float] = {}

    for j, t in enumerate(panel.tickers):
        if t == p.cash_ticker:
            continue
        # Need full history for the longest lookback + SMA.
        if i < max(max_lb, p.sma_window) or np.isnan(P[i, j]) or np.isnan(P[i - max_lb, j]) or np.isnan(P[i - p.sma_window, j]):
            rows.append(AssetSignal(t, float("nan"), float("nan"), False, float("nan"), False, False, 0.0))
            continue
        score = float(np.mean([P[i, j] / P[i - L, j] - 1.0 for L in p.lookbacks]))
        sma = float(np.nanmean(P[i - p.sma_window + 1 : i + 1, j]))
        abs_mom = float(P[i, j] / P[i - 252, j] - 1.0) if i >= 252 and not np.isnan(P[i - 252, j]) else score
        above = P[i, j] > sma
        vol = float(max(1e-4, np.std(ret[i - p.vol_window + 1 : i + 1, j]) * np.sqrt(252)))
        eligible = bool(above and abs_mom > 0)
        if eligible:
            scores[j] = score
            vols[j] = vol
        rows.append(AssetSignal(t, score, vol, above, abs_mom, eligible, False, 0.0))

    # Select top-N eligible by score; inverse-vol weight; slack -> cash.
    weights = np.zeros(N)
    if scores:
        picks = sorted(scores, key=lambda j: scores[j], reverse=True)[: p.top_n]
        inv = np.array([1.0 / vols[j] for j in picks])
        inv = inv / inv.sum()
        for k, j in enumerate(picks):
            weights[j] = float(inv[k] * (len(picks) / p.top_n))  # <N picks -> slack to cash
    if cash_j >= 0:
        weights[cash_j] += max(0.0, 1.0 - weights.sum())

    # Stamp weights/selection back onto rows.
    by_ticker = {s.ticker: s for s in rows}
    for j, t in enumerate(panel.tickers):
        w = float(weights[j])
        if t == p.cash_ticker:
            rows.append(AssetSignal(t, float("nan"), float("nan"), True, float("nan"), True, w > 0, w))
            continue
        if t in by_ticker:
            s = by_ticker[t]
            s.weight = w
            s.selected = w > 0

    return SignalSet(asof_index=i, signals=rows)


def target_weights(panel: PricePanel, i: int, p: StrategyParams) -> dict[str, float]:
    return compute_signals(panel, i, p).weights()
